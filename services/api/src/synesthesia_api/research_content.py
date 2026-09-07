"""Exact canonical text and offset-linked structure, never a replacement summary."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from synesthesia_worker.tribe.alignment import _source_tokens

MAX_UPLOAD = 8 * 1024 * 1024
MAX_SOURCE = 1_000_000
VERSION = 'source-structure-1'
ROLE_RULES = (
    ('exception', r'\b(?:except|unless|however|although|nevertheless|but)\b'),
    ('negation', r'\b(?:not|never|neither|cannot|no)\b'),
    ('evidence', r'\b(?:evidence|experiment|observed|measured|found|showed|data)\b'),
    ('cause', r'\b(?:because|causes?|therefore|consequently|leads? to|results? in)\b'),
    ('definition', r'\b(?:defined as|refers to|means|is called)\b'),
    ('quantity', r'\b\d+(?:\.\d+)?(?:%|\b)'),
)


def source_hash(text: str) -> str:
    return 'sha256:' + hashlib.sha256(text.encode('utf-8')).hexdigest()


def structure(text: str) -> dict:
    if not text.strip() or len(text) > MAX_SOURCE:
        raise ValueError('Use visible text up to one million codepoints.')
    if any(unicodedata.category(c) in ('Cs', 'Cc') and c not in '\n\r\t' for c in text):
        raise ValueError('Unsupported control characters or malformed Unicode.')
    headings = list(re.finditer(r'(?m)^(?:#{1,6}\s+.+|(?:CHAPTER|Chapter|PART|Part)\s+[^\n]+)', text))
    sections = []
    starts = [(m.start(), m.group().lstrip('# ').strip()) for m in headings]
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, 'Opening'))
    passages = []
    for number, (start, title) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(text)
        sections.append({'index': number, 'title': title[:160], 'start': start, 'end': end})
        cursor = start
        while cursor < end:
            tokens = _source_tokens(text[cursor:min(end, cursor + 2000)])
            stop = min(end, cursor + 2000)
            if len(tokens) > 120:
                stop = cursor + tokens[120].start
            elif stop < end:
                # Never split a word or a combining/ZWJ sequence at the size cap.
                boundaries = list(re.finditer(r'\s+', text[cursor:stop]))
                if not boundaries:
                    raise ValueError('An unbroken text run exceeds the 2000-codepoint inference limit.')
                stop = cursor + boundaries[-1].end()
            piece = text[cursor:stop]
            words = len(_source_tokens(piece))
            passages.append({'index': len(passages), 'section': number, 'start': cursor,
                             'end': stop, 'words': words, 'source_sha256': source_hash(piece)})
            cursor = stop
    relations = []
    for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|\n|$)', text):
        roles = [name for name, pattern in ROLE_RULES if re.search(pattern, m.group(), re.I)]
        if roles:
            relations.append({'start': m.start(), 'end': m.end(), 'roles': roles,
                              'basis': 'English lexical heuristic; review source'})
    return {'sections': sections, 'passages': passages, 'relations': relations,
            'coverage': {'source_codepoints': len(text), 'covered_codepoints': sum(p['end'] - p['start'] for p in passages),
                         'scope': 'canonical extracted text, not figures or guaranteed knowledge coverage'}}


def extract_epub(data: bytes) -> tuple[str, list[str]]:
    import io
    import posixpath
    import zipfile
    from urllib.parse import unquote
    from bs4 import BeautifulSoup
    from defusedxml.ElementTree import fromstring

    warnings = ['EPUB text follows spine order. Images, equations, styling and layout are not reconstructed. Check extraction against your original book.']
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > 4000 or sum(m.file_size for m in members) > 32 * 1024 * 1024:
                raise ValueError('EPUB expands beyond safe limits.')
            if any(m.file_size > MAX_UPLOAD or '..' in m.filename.split('/') or m.filename.startswith('/') for m in members):
                raise ValueError('Unsafe EPUB member.')
            container = fromstring(archive.read('META-INF/container.xml'))
            rootfile = next(e for e in container.iter() if e.tag.rsplit('}', 1)[-1] == 'rootfile')
            opf = rootfile.attrib['full-path']
            package = fromstring(archive.read(opf))
            manifest = {e.attrib['id']: e.attrib['href'] for e in package.iter() if e.tag.rsplit('}', 1)[-1] == 'item'}
            pieces = []
            total = 0
            for ref in package.iter():
                if ref.tag.rsplit('}', 1)[-1] != 'itemref':
                    continue
                href = unquote(manifest[ref.attrib['idref']].split('#')[0])
                path = posixpath.normpath(posixpath.join(posixpath.dirname(opf), href))
                if path.startswith(('../', '/')) or ':' in href:
                    raise ValueError('Unsafe EPUB reference.')
                soup = BeautifulSoup(archive.read(path), 'html.parser')
                for node in soup.select('script, style, head'):
                    node.decompose()
                for node in soup.find_all(['p', 'div', 'h1', 'h2', 'h3', 'li', 'br']):
                    node.insert_before('\n')
                    node.insert_after('\n')
                text = soup.get_text().strip()
                total += len(text)
                if total > MAX_SOURCE:
                    raise ValueError('Extracted text exceeds one million codepoints.')
                pieces.append(text)
            return '\n\n'.join(pieces), warnings
    except (KeyError, StopIteration, zipfile.BadZipFile) as error:
        raise ValueError('Invalid or unsupported EPUB structure.') from error


def import_book(filename: str, data: bytes) -> dict:
    if len(data) > MAX_UPLOAD:
        raise ValueError('Files must be at most 8 MiB.')
    extension = Path(filename).suffix.lower()
    warnings = []
    pages = []
    if extension == '.pdf':
        import json
        import subprocess
        import sys
        try:
            result = subprocess.run([sys.executable, '-m', 'synesthesia_api.pdf_extract'], input=data,
                                    capture_output=True, timeout=20, check=True)
            extracted = json.loads(result.stdout)
            text, pages = extracted['text'], extracted['pages']
            warnings = ['PDF extraction preserves canonical text order, not visual layout. Figures, equations and scanned text may be missing. Check the original; this is not complete multimodal book coverage.']
        except (subprocess.SubprocessError, ValueError, KeyError) as error:
            raise ValueError('PDF could not be safely extracted. Use an unencrypted text PDF, UTF-8 text or EPUB; image-only scans need OCR elsewhere.') from error
    elif extension == '.epub':
        text, warnings = extract_epub(data)
    elif extension in ('.txt', '.md'):
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError as error:
            raise ValueError('Text files must be UTF-8.') from error
    else:
        raise ValueError('Choose UTF-8 TXT, Markdown or DRM-free EPUB.')
    return {'title': Path(filename).stem[:160] or 'Untitled', 'filename': Path(filename).name,
            'text': text, 'source_sha256': source_hash(text), 'original_sha256': hashlib.sha256(data).hexdigest(),
            'structure_version': VERSION, 'warnings': warnings, 'pdf_pages': pages, **structure(text)}

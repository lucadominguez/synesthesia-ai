"""Isolated PDF text extractor. Never renders, executes scripts or fetches URLs."""
import io
import json
import resource
import sys


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(sys.stdin.buffer.read(8 * 1024 * 1024 + 1)), strict=True)
    if reader.is_encrypted or len(reader.pages) > 1000:
        raise ValueError('Encrypted PDF or excessive page count.')
    pieces, pages, total = [], [], 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ''
        pages.append({'page': i + 1, 'start': total, 'end': total + len(text)})
        pieces.append(text)
        total += len(text) + 2
        if total > 1_000_000:
            raise ValueError('Extracted text too large.')
    source = '\n\n'.join(pieces)
    if not source.strip():
        raise ValueError('No extractable text; OCR is not performed.')
    print(json.dumps({'text': source, 'pages': pages}))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        sys.exit(1)

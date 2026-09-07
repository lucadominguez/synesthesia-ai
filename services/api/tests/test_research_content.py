"""Source coverage is not a summary-quality proxy."""
import importlib.util


def test_book_passages_cover_every_original_codepoint():
    assert importlib.util.find_spec('synesthesia_api.research_content'), 'source-linked book import is missing'
    from synesthesia_api.research_content import import_book
    text = '# Chapter one\n\n' + ('A cause is not always an explanation. 👩🏽‍💻 e\u0301  37%\n' * 45) + '\n# Chapter two\nExceptions matter.\n'
    book = import_book('study.md', text.encode())
    assert book['text'] == text
    assert ''.join(text[p['start']:p['end']] for p in book['passages']) == text
    assert all(p['end'] - p['start'] <= 2000 and p['words'] <= 120 for p in book['passages'])
    assert len(book['sections']) == 2
    assert book['coverage']['source_codepoints'] == book['coverage']['covered_codepoints'] == len(text)


def test_pdf_text_is_bounded_and_blank_scans_are_rejected():
    import io, pytest
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, DictionaryObject, DecodedStreamObject
    from synesthesia_api.research_content import import_book
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({NameObject('/Type'):NameObject('/Font'), NameObject('/Subtype'):NameObject('/Type1'), NameObject('/BaseFont'):NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):writer._add_object(font)})})
    stream = DecodedStreamObject(); stream.set_data(b'BT /F1 12 Tf 50 700 Td (Energy and evidence. 37 particles.) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    output=io.BytesIO();writer.write(output)
    book=import_book('paper.pdf',output.getvalue())
    assert '37 particles' in book['text']
    assert book['warnings']
    blank=PdfWriter();blank.add_blank_page(width=100,height=100);output=io.BytesIO();blank.write(output)
    with pytest.raises(ValueError): import_book('scan.pdf',output.getvalue())


def test_epub_spine_order_and_untrusted_content():
    import io, zipfile, pytest
    from synesthesia_api.research_content import import_book
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        z.writestr('META-INF/container.xml', '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        z.writestr('book.opf', '<package><manifest><item id="one" href="one.xhtml"/><item id="two" href="two.xhtml"/></manifest><spine><itemref idref="two"/><itemref idref="one"/></spine></package>')
        z.writestr('one.xhtml', '<html><body><h1>Chapter One</h1><p>first <img src="x.png"/> end</p><script>bad()</script></body></html>')
        z.writestr('two.xhtml', '<html><body><h1>Chapter Two</h1><p>second &amp; exact</p></body></html>')
    book = import_book('safe.epub', stream.getvalue())
    assert book['text'].index('second') < book['text'].index('first')
    assert 'bad()' not in book['text']
    assert book['warnings']
    with pytest.raises(ValueError):
        import_book('x.txt', b'\xff')
    with pytest.raises(ValueError):
        import_book('x.txt', b'a' * 1_000_001)

"""Small deterministic functional benchmark for document retrieval."""
from io import BytesIO
from zipfile import ZipFile

from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from retrieval import DocumentIndex, read_document


def make_pdf():
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): font})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 30 200 Td (The wind turbine hub height is 80 metres.) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_docx():
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        archive.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>The maintenance interval is 90 days.</w:t></w:r></w:p></w:body></w:document>')
    return buffer.getvalue()


if __name__ == '__main__':
    documents = [
        ('solar.txt', b'The solar plant capacity is 30 MW. Solar irradiance is measured in watts per square metre.'),
        ('wind.pdf', make_pdf()),
        ('maintenance.docx', make_docx()),
        ('network.md', b'HTTP status code 503 indicates service unavailable. The request timeout is five seconds.'),
    ]
    index = DocumentIndex([p for filename, content in documents for p in read_document(filename, content)])
    cases = [
        ('What is the solar plant capacity?', 'solar.txt', '30 MW'),
        ('What is wind turbine hub height?', 'wind.pdf', '80 metres'),
        ('What is the maintenance interval?', 'maintenance.docx', '90 days'),
        ('Which HTTP status indicates service unavailable?', 'network.md', '503'),
        ('What is the request timeout?', 'network.md', 'five seconds'),
    ]
    for question, source, answer in cases:
        sources = index.search(question)
        assert sources and sources[0].source.startswith(source), (question, sources)
        assert answer in index.extract_answer(question, sources), question
        print('PASS', question, sources[0].source)
    assert not index.search('What is the recipe for chocolate cake?')
    print('PASS unrelated question')
    print(f'{len(cases) + 1}/{len(cases) + 1} functional checks passed.')

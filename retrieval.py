from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile, BadZipFile
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Passage:
    source: str
    text: str


def read_document(name, content):
    suffix = Path(name).suffix.lower()
    try:
        if suffix == '.pdf':
            pages = [(f'{name}, page {i}', page.extract_text() or '')
                     for i, page in enumerate(PdfReader(BytesIO(content)).pages, 1)]
        elif suffix == '.docx':
            with ZipFile(BytesIO(content)) as archive:
                tree = ElementTree.fromstring(archive.read('word/document.xml'))
            namespace = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            text = '\n'.join(''.join(p.itertext()) for p in tree.findall('.//w:p', namespace))
            pages = [(name, text)]
        elif suffix in {'.txt', '.md'}:
            pages = [(name, content.decode('utf-8-sig'))]
        else:
            raise ValueError(f'Unsupported file type: {suffix}')
    except (BadZipFile, KeyError, UnicodeDecodeError, ElementTree.ParseError, PdfReadError) as error:
        raise ValueError(f'Cannot read {name}.') from error
    passages = []
    for source, text in pages:
        words = text.split()
        for start in range(0, len(words), 150):
            passage = ' '.join(words[start:start + 180])
            if passage:
                passages.append(Passage(f'{source}, passage {start // 150 + 1}', passage))
            if start + 180 >= len(words):
                break
    if not passages:
        raise ValueError(f'No readable text in {name}. Scanned PDFs require OCR first.')
    return passages


class DocumentIndex:
    def __init__(self, passages):
        if not passages:
            raise ValueError('No readable passages.')
        self.passages = passages
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([p.text for p in passages])

    def search(self, question, limit=3):
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix)[0]
        return [self.passages[i] for i in scores.argsort()[::-1][:limit] if scores[i] >= .08]

    def extract_answer(self, question, sources):
        if not sources:
            return 'I could not find relevant information in the uploaded documents.'
        sentences = []
        for number, passage in enumerate(sources, 1):
            sentences.extend((number, text) for text in re.split(r'(?<=[.!?])\s+', passage.text) if text.strip())
        query = self.vectorizer.transform([question])
        matrix = self.vectorizer.transform([text for _, text in sentences])
        scores = cosine_similarity(query, matrix)[0]
        best = [i for i in scores.argsort()[::-1][:3] if scores[i] > 0]
        return '\n\n'.join(f'{sentences[i][1]} [{sentences[i][0]}]' for i in best) or 'No matching passage found.'

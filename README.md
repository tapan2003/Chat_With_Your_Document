# Chat With Your Document

A Streamlit app for asking questions about uploaded documents and viewing the source passages behind answers.

## Features

- Upload PDF, DOCX, TXT or Markdown files directly in the app.
- Break documents into overlapping passages and index them using TF-IDF.
- Retrieve relevant passages with cosine similarity and display their source and page references.
- Local extractive answers without an API key, or optional Gemini-generated answers using retrieved context.
- With Gemini selected, only retrieved passages and the question are sent with the request. An API key can be entered in the sidebar or set using GEMINI_API_KEY.

## Run

```bash
pip install -r requirements.txt
streamlit run ChatWithDocument.py
```

The app supports text-based PDFs. Scans require OCR first. Each question is retrieved independently; conversation messages are displayed for context. Local answers quote matching sentences, and the Gemini mode is optional. The local retrieval benchmark is a small functional check, not a general language-model quality evaluation.

## Evaluation

```bash
python evaluate.py
```

The evaluation covers document parsing, relevant passage retrieval, source attribution, and questions with no matching passage.

Gemini integration uses the [Google Gen AI SDK](https://ai.google.dev/gemini-api/docs). Choose an available model in the sidebar. Live API testing requires an active user-provided key.

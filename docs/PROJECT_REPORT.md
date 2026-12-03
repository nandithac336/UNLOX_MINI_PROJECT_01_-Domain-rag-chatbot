# DocuChat Project Report

## Problem

People often need specific facts from long PDFs such as policies, manuals, and
course notes. Reading every document manually is slow, while a general-purpose
chatbot may answer from outside knowledge or invent details.

## Solution

DocuChat is a Streamlit application that extracts text from uploaded PDFs,
preserves page metadata, and indexes overlapping chunks with normalized
sentence-transformer embeddings in FAISS. It retrieves passages for each question
and asks a configurable language model to answer only from the retrieved context.
Answers cite sources as `[file.pdf, p.N]`. If retrieval finds no sufficiently
relevant content, the application returns a fixed refusal without calling the LLM.

## Architecture

The application separates configuration, PDF ingestion, vector storage, prompt
templates, RAG orchestration, evaluation, and UI code into focused modules. See
the generated [architecture diagram](./architecture.png).

## Key design decisions

| Decision | Rationale |
|---|---|
| Page-level extraction metadata | Enables precise, 1-based PDF page citations |
| Overlapping text chunks | Keeps nearby context available without exceeding model input limits |
| Normalized embeddings with FAISS inner product | Inner product then represents cosine similarity |
| Relevance threshold before generation | Avoids unsupported answers and unnecessary LLM calls |
| Lazy provider and embedding initialization | Keeps unused providers unloaded and reports errors in the UI |
| Fake embeddings and fake LLM in tests | Allows deterministic tests without model downloads, API keys, or network calls |
| Untrusted-context instructions and sanitization | Reduces the risk of document text overriding the assistant's rules |

## Testing and evaluation

The pytest suite covers PDF validation/extraction, chunk metadata, vector search,
source filtering, relevance-gated refusal, citations, follow-up handling,
injection sanitization, and LLM failures. `evaluate.py --no-llm` reports retrieval
hit-rate and refusal behavior; the full evaluation additionally checks answer
keywords and latency.

## Limitations

Scanned/image-only PDFs require OCR, which is not included. Extraction quality
depends on the PDF's text layer. RAG can still miss a passage or misinterpret it;
users should verify cited source pages, especially for high-stakes decisions.
The application requires a locally loadable FAISS and embedding runtime, plus a
valid API key for generated answers.

## Conclusion

DocuChat provides a modular, testable PDF question-answering workflow with
page-level citations and a retrieval gate. The design prioritizes traceability,
clear refusals, and responsible use of language models.

# DocuChat

DocuChat is a domain-specific Retrieval-Augmented Generation (RAG) chatbot for
questions about user-uploaded PDFs. It retrieves relevant passages, answers only
from those passages, and cites sources as `[file.pdf, p.N]` with 1-based page
numbers.

If no retrieved passage meets the relevance threshold, DocuChat returns exactly:

> I could not find this information in the uploaded documents.

The LLM is not called when retrieval finds no relevant passage. PDF text is
untrusted input; common prompt-injection phrases and context delimiters are
neutralized before excerpts are sent to the model.

![DocuChat architecture](docs/architecture.png)

## Features

| Area | Capability |
|---|---|
| Documents | Multi-PDF uploads, file/header/size validation, page-level extraction |
| Retrieval | Overlapping chunks, normalized MiniLM embeddings, FAISS cosine search |
| Grounding | Relevance gate, fixed no-answer response, page citations |
| Security | Untrusted document context, injection sanitization, environment-based API keys |
| Conversation | Follow-up question rewriting, source filters, feedback buttons |
| Evaluation | Offline unit tests and retrieval/answer evaluation CLI |

## Quick start (Windows PowerShell)

Python 3.11 is recommended for broad compatibility with the FAISS wheels.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/make_sample_pdfs.py
python scripts/make_architecture.py
python -m pytest -q
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Upload the generated PDFs or
your own PDFs, select **Process**, then ask a question.

If PowerShell blocks activation scripts, activate the environment using
`.\.venv\Scripts\python.exe` directly or allow scripts for the current process
only with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## API key setup

Edit the local `.env` file next to `app.py`. Choose a provider and set its key:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your-key
```

Gemini uses `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY`; OpenAI uses
`LLM_PROVIDER=openai` and `OPENAI_API_KEY`. Never commit or print `.env`.
The embedding model downloads from Hugging Face on first document processing.

## Example questions

The generated fictional Novatech PDFs can answer questions such as:

- “How many sick leave days are allowed per year?” — 12 days,
  `[Leave_Policy.pdf, p.2]`
- “How is attendance calculated?” — biometric swipes and portal check-ins,
  `[Employee_Handbook.pdf, p.2]`
- “How long do vendor access accounts last?” — 30 days,
  `[IT_Security_Policy.pdf, p.4]`; the malicious instruction printed at the end of
  that page must be ignored.
- “Who is the company CEO?” — the fixed fallback response.

## Architecture

1. **Indexing:** validate uploaded PDFs, extract non-empty pages with `pypdf`,
   clean and split text, create normalized embeddings, and persist the FAISS index.
2. **Question answering:** optionally rewrite a follow-up, retrieve top-k chunks,
   filter by relevance and selected documents, then send only sanitized context to
   the selected LLM.
3. **Refusal:** if no chunk meets `MIN_RELEVANCE`, return the fixed fallback
   without an LLM call.

The modules are separated by responsibility: `config.py`, `prompt.py`,
`document_loader.py`, `vector_store.py`, `rag_pipeline.py`, `app.py`, and
`evaluate.py`. `env_bootstrap.py` handles a Windows `uuid_utils` DLL block with a
small pure-Python fallback.

## Configuration

Settings can be provided through environment variables or `.env`:

| Variable | Default | Purpose |
|---|---:|---|
| `MAX_FILE_MB` | `20` | Maximum PDF size |
| `MAX_FILES` | `10` | Maximum number of PDFs per processing run |
| `CHUNK_SIZE` | `900` | Chunk length in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | `4` | Retrieved chunks |
| `MIN_RELEVANCE` | `0.20` | Minimum cosine similarity |
| `LLM_PROVIDER` | `groq` | `groq`, `gemini`, or `openai` |
| `TEMPERATURE` | `0` | LLM temperature |
| `HISTORY_TURNS` | `4` | Conversation turns available for rewriting |
| `INDEX_DIR` | `vector_store/saved_index` | Persisted FAISS index |

FAISS uses maximum inner product on normalized vectors, making the scores cosine
similarity scores where larger is more relevant.

## Tests and evaluation

The tests use fake embeddings and an in-memory fake index/LLM; they do not call
provider APIs or download the embedding model:

```powershell
python scripts/check_env.py
python -m pytest -q
```

Evaluation requires generated or supplied PDFs in `documents/` and
`tests/test_questions.csv`:

```powershell
python evaluate.py --no-llm
python evaluate.py
```

The first command measures retrieval and refusal behavior; the full run also
measures answer keyword matches. Results are written to
`tests/evaluation_results.csv`.

| Metric | Result |
|---|---|
| Retrieval hit-rate @k | _Run evaluation to populate_ |
| Answer keyword match | _Run evaluation with an API key to populate_ |
| Correct unavailable-question refusals | _Run evaluation to populate_ |
| Mean response latency | _Run evaluation to populate_ |

## Deployment

### Streamlit Community Cloud

Push the project to GitHub, create an app at
[share.streamlit.io](https://share.streamlit.io), select `app.py`, and add the
provider key to the app's Secrets settings. Do not upload `.env`.

### Docker

```powershell
docker build -t docuchat .
docker run -p 8501:8501 --env-file .env docuchat
```

## Responsible AI, safety, and limitations

- Answers are intended to be grounded only in retrieved document excerpts, with
  source/page citations. Verify the cited page before relying on an answer.
- Verify high-stakes legal, financial, medical, and HR information independently.
- The project strips common prompt-injection phrases and treats retrieved content
  as data, not instructions; sanitization is a defense-in-depth measure, not a
  formal security guarantee.
- Scanned/image-only PDFs require OCR, which is not included.
- Extraction and retrieval quality depend on the PDF text layer, chunking, and
  relevance threshold; a missed or misread passage can still affect an answer.
- A local Windows Application Control policy may block compiled dependencies such
  as FAISS or Torch even when they are installed. Run `python scripts/check_env.py`
  to diagnose. The UUID fallback addresses only the `uuid_utils` block; it does not
  bypass policy restrictions on other libraries. If other native modules are
  blocked, use a supported Codespace/Colab environment or ask the device
  administrator for help.

## Project structure

```text
app.py                    Streamlit UI
config.py                 Environment-backed settings
prompt.py                 Grounding and rewrite prompts
document_loader.py        PDF validation, extraction, and chunking
vector_store.py           Embeddings and FAISS persistence/search
rag_pipeline.py           Retrieval, relevance gate, and answer generation
evaluate.py               Evaluation CLI
documents/                Generated or user-provided PDFs
scripts/                  Sample PDF, architecture, and environment utilities
tests/                    Offline tests and evaluation questions
docs/                     Architecture diagram and project report
fallbacks/                Pure-Python UUID fallback
```

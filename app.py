"""Streamlit interface for asking questions about uploaded PDFs."""

import env_bootstrap  # noqa: F401
import csv
import hashlib
import logging
import time
from datetime import datetime
from typing import Any

import streamlit as st

import config
import prompt
import vector_store
from document_loader import chunk_documents, load_uploaded_files
from rag_pipeline import RAGPipeline, get_llm

log = logging.getLogger(__name__)

st.set_page_config(page_title="DocuChat - PDF Q&A", page_icon="📄", layout="wide")

for key, initial_value in {
    "messages": [],
    "index": None,
    "doc_names": [],
    "reports": [],
    "uploader_key": 0,
    "feedback": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = initial_value


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def embeddings() -> Any:
    """Cache the local embedding model for the Streamlit session."""
    return vector_store.get_embeddings()


@st.cache_resource(show_spinner=False)
def llm_for(provider: str) -> Any:
    """Cache the selected provider's chat model."""
    return get_llm(provider)


def save_feedback(message_id: str, question: str, answer: str, value: str) -> None:
    """Append user feedback to the configured CSV file."""
    is_new_file = not config.FEEDBACK_FILE.exists()
    config.FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with config.FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["timestamp", "message_id", "question", "answer", "feedback"])
        writer.writerow(
            [datetime.now().isoformat(timespec="seconds"), message_id, question, answer, value]
        )


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render source-page citations and short retrieved excerpts."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(
                f"**{source['document']}** - page **{source['page']}** "
                f"· relevance `{source['score']:.2f}`"
            )
            st.caption(source["snippet"])


if st.session_state.index is None and (config.INDEX_DIR / "index.faiss").is_file():
    try:
        loaded_index = vector_store.load_index(embeddings())
        if loaded_index is not None:
            st.session_state.index, st.session_state.doc_names = loaded_index
    except Exception:
        log.exception("Could not restore the saved document index.")
        st.sidebar.warning("The saved index could not be loaded. Upload and process the PDFs again.")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader(
        f"Upload PDFs (up to {config.MAX_FILES} files, {config.MAX_FILE_MB} MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if files:
        st.caption("Selected: " + ", ".join(file.name for file in files))

    process_column, clear_column = st.columns(2)
    process = process_column.button(
        "Process", type="primary", use_container_width=True, disabled=not files
    )
    clear_documents = clear_column.button("Clear docs", use_container_width=True)

    if clear_documents:
        try:
            vector_store.clear_index()
            st.session_state.update(
                index=None,
                doc_names=[],
                reports=[],
                messages=[],
                uploader_key=st.session_state.uploader_key + 1,
            )
            st.rerun()
        except OSError:
            log.exception("Could not clear the saved document index.")
            st.error("Could not clear the saved index. Check the application folder permissions.")

    if process and files:
        if len(files) > config.MAX_FILES:
            st.error(f"Please upload at most {config.MAX_FILES} files.")
        else:
            processing_stage = "extracting PDF text"
            try:
                with st.status("Processing documents...", expanded=True) as status:
                    started = time.perf_counter()
                    processing_stage = "extracting PDF text"
                    pages, reports, errors = load_uploaded_files(
                        (file.name, file.getvalue()) for file in files
                    )
                    for error in errors:
                        st.error(error)
                    if not pages:
                        status.update(label="No usable text found", state="error")
                    else:
                        processing_stage = "chunking document text"
                        chunks = chunk_documents(pages)
                        processing_stage = "loading embedding model"
                        embedding_model = embeddings()
                        processing_stage = "building FAISS index"
                        index = vector_store.build_index(chunks, embedding_model)
                        names = [report.name for report in reports if report.pages_with_text]
                        processing_stage = "saving FAISS index"
                        vector_store.save_index(index, doc_names=names)
                        st.session_state.update(
                            index=index,
                            doc_names=names,
                            reports=reports,
                            messages=[],
                        )
                        status.update(
                            label=(
                                f"Ready: {len(pages)} pages, {len(chunks)} chunks "
                                f"({time.perf_counter() - started:.1f}s)"
                            ),
                            state="complete",
                        )
                for report in reports:
                    if report.looks_scanned:
                        st.warning(
                            f"'{report.name}' has no extractable text. OCR is not enabled."
                        )
                    elif report.empty_pages:
                        st.info(
                            f"'{report.name}': skipped {len(report.empty_pages)} empty page(s)."
                        )
            except Exception as exc:
                log.exception("Document processing failed.")
                st.error(
                    f"Document processing failed during {processing_stage}: "
                    f"{type(exc).__name__}: {exc}"
                )

    if st.session_state.doc_names:
        st.success(f"{len(st.session_state.doc_names)} document(s) indexed")
        for name in st.session_state.doc_names:
            st.markdown(f"- {name}")

    st.divider()
    st.header("Settings")
    providers = list(config.LLM_MODELS)
    provider = st.selectbox(
        "LLM provider",
        providers,
        index=providers.index(config.LLM_PROVIDER)
        if config.LLM_PROVIDER in providers
        else 0,
    )
    top_k = st.slider("Chunks to retrieve", 1, 8, config.TOP_K)
    min_relevance = st.slider(
        "Minimum relevance",
        0.0,
        0.6,
        config.MIN_RELEVANCE,
        0.01,
        help="Chunks below this cosine similarity are ignored.",
    )
    selected_sources = st.multiselect("Search only in", st.session_state.doc_names)
    show_debug = st.toggle("Show rewritten question", value=False)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("DocuChat - Ask your documents")
st.caption(
    "Answers are grounded in your uploaded PDFs and include page citations."
)
st.info(prompt.DISCLAIMER, icon="⚠️")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))
            if message.get("meta"):
                st.caption(message["meta"])

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.index is None,
)
if st.session_state.index is None:
    st.write("Upload one or more PDFs in the sidebar and click **Process** to begin.")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        pipeline = RAGPipeline(
            st.session_state.index,
            llm_factory=lambda: llm_for(provider),
        )
        with st.spinner("Searching documents and generating an answer..."):
            result = pipeline.ask(
                question,
                history=history,
                k=top_k,
                min_score=min_relevance,
                sources=selected_sources or None,
            )
        if result.error:
            st.error(result.answer)
        else:
            st.markdown(result.answer)
        source_data = [source.__dict__ for source in result.sources]
        render_sources(source_data)
        meta = f"{result.latency_s:.1f}s"
        if show_debug and result.standalone_question != question:
            meta += f" · rewritten as: *{result.standalone_question}*"
        st.caption(meta)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": source_data,
            "meta": meta,
            "question": question,
        }
    )

messages = st.session_state.messages
if messages and messages[-1]["role"] == "assistant":
    last_message = messages[-1]
    message_id = hashlib.sha256(
        (last_message["question"] + last_message["content"]).encode("utf-8")
    ).hexdigest()[:12]
    if message_id in st.session_state.feedback:
        st.caption(f"Thanks for your feedback ({st.session_state.feedback[message_id]}).")
    else:
        useful_column, incorrect_column, _ = st.columns([1, 1, 8])
        for column, label, value in (
            (useful_column, "👍", "useful"),
            (incorrect_column, "👎", "incorrect"),
        ):
            if column.button(label, key=f"feedback_{value}_{message_id}"):
                try:
                    save_feedback(
                        message_id,
                        last_message["question"],
                        last_message["content"],
                        value,
                    )
                    st.session_state.feedback[message_id] = value
                    st.rerun()
                except OSError:
                    log.exception("Could not save answer feedback.")
                    st.error("Feedback could not be saved. Check application folder permissions.")

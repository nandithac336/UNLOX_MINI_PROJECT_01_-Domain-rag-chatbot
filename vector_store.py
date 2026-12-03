"""Embedding setup and FAISS index persistence and retrieval."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import config

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_community.vectorstores import FAISS


class SearchIndex(Protocol):
    """Small index interface used by retrieval and offline pipeline tests."""

    def similarity_search_with_score(
        self,
        query: str,
        k: int,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """Return the top-k documents and their inner-product scores."""


def _faiss_types() -> tuple[Any, Any]:
    """Import FAISS only when an index is built, saved, or loaded."""
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

    return FAISS, DistanceStrategy


def _exception_details(error: Exception) -> str:
    """Include nested causes so wrapped native-library errors remain diagnosable."""
    details: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " caused by ".join(details)


def get_embeddings() -> Embeddings:
    """Create normalized sentence-transformer embeddings (model import is lazy)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        log.exception("Could not initialize embedding model %s", config.EMBEDDING_MODEL)
        raise RuntimeError(
            f"Could not load embedding model '{config.EMBEDDING_MODEL}'. Check "
            "sentence-transformers/PyTorch availability, network access, and model "
            f"permissions. Underlying error: {_exception_details(exc)}"
        ) from exc


def build_index(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """Build a cosine-similarity FAISS index from normalized embeddings."""
    if not chunks:
        raise ValueError("No text chunks to index. The PDFs may contain scanned images.")
    try:
        faiss_class, distance_strategy = _faiss_types()
        return faiss_class.from_documents(
            chunks,
            embeddings,
            distance_strategy=distance_strategy.MAX_INNER_PRODUCT,
        )
    except Exception as exc:
        log.exception("Could not build FAISS index from %d chunks", len(chunks))
        raise RuntimeError(
            f"Could not build the FAISS index from {len(chunks)} chunks. Check that "
            "FAISS and the embedding runtime are available. "
            f"Underlying error: {_exception_details(exc)}"
        ) from exc


def save_index(
    index: FAISS,
    path: Path | None = None,
    doc_names: list[str] | None = None,
) -> Path:
    """Persist the FAISS index and its list of source document names."""
    target = Path(path or config.INDEX_DIR)
    try:
        target.mkdir(parents=True, exist_ok=True)
        index.save_local(str(target))
        manifest = target / "manifest.json"
        manifest.write_text(
            json.dumps({"documents": doc_names or []}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        log.exception("Could not save FAISS index to %s", target)
        raise RuntimeError(
            f"Could not save the FAISS index to '{target}'. Check directory "
            "permissions, available storage, and FAISS availability. "
            f"Underlying error: {_exception_details(exc)}"
        ) from exc
    return target


def load_index(
    embeddings: Embeddings,
    path: Path | None = None,
) -> tuple[FAISS, list[str]] | None:
    """Load an app-created index if one exists, otherwise return None."""
    target = Path(path or config.INDEX_DIR)
    if not (target / "index.faiss").is_file():
        return None
    faiss_class, distance_strategy = _faiss_types()
    # The pickle docstore must only be loaded from a trusted, app-managed directory.
    index = faiss_class.load_local(
        str(target),
        embeddings,
        distance_strategy=distance_strategy.MAX_INNER_PRODUCT,
        allow_dangerous_deserialization=True,
    )
    manifest_path = target / "manifest.json"
    names = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("documents", [])
        if manifest_path.is_file()
        else []
    )
    return index, names


def clear_index(path: Path | None = None) -> None:
    """Remove only the known files belonging to the persisted DocuChat index."""
    target = Path(path or config.INDEX_DIR)
    for filename in ("index.faiss", "index.pkl", "manifest.json"):
        file_path = target / filename
        if file_path.is_file():
            file_path.unlink()


def search(
    index: SearchIndex,
    query: str,
    k: int,
    min_score: float,
    sources: list[str] | None = None,
) -> list[tuple[Document, float]]:
    """Return top-k chunks meeting the cosine threshold, optionally source-filtered."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    search_options: dict[str, Any] = {}
    if sources:
        allowed_sources = set(sources)
        search_options = {
            "filter": lambda metadata: metadata.get("source") in allowed_sources,
            "fetch_k": max(50, k * 10),
        }
    matches = index.similarity_search_with_score(query, k=k, **search_options)
    return [
        (document, float(score))
        for document, score in matches
        if float(score) >= min_score
    ]

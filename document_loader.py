"""PDF validation, page-level text extraction, and document chunking."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from typing import BinaryIO, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config

log = logging.getLogger(__name__)


class PDFValidationError(ValueError):
    """Raised when an uploaded file is not a readable, acceptable PDF."""


@dataclass
class LoadReport:
    """Extraction summary for one uploaded PDF."""

    name: str
    total_pages: int = 0
    pages_with_text: int = 0
    empty_pages: list[int] = field(default_factory=list)

    @property
    def looks_scanned(self) -> bool:
        """Return whether the PDF has pages but no extractable text."""
        return self.total_pages > 0 and self.pages_with_text == 0


def validate_pdf(name: str, data: bytes) -> None:
    """Validate a PDF's filename, size, and magic header."""
    if not name.lower().endswith(".pdf"):
        raise PDFValidationError(f"'{name}' is not a .pdf file.")
    if not data:
        raise PDFValidationError(f"'{name}' is empty.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > config.MAX_FILE_MB:
        raise PDFValidationError(
            f"'{name}' is {size_mb:.1f} MB; the limit is {config.MAX_FILE_MB} MB."
        )
    if not data.lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(f"'{name}' does not look like a PDF (invalid header).")


def clean_text(text: str) -> str:
    """Normalize whitespace and join words split by line-end hyphens."""
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(name: str, data: bytes) -> tuple[list[Document], LoadReport]:
    """Extract non-empty pages with source names and 1-based page metadata."""
    validate_pdf(name, data)
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise PDFValidationError(f"'{name}' is password protected.")
        page_count = len(reader.pages)
    except PDFValidationError:
        raise
    except Exception as exc:
        log.warning("Could not read PDF %s: %s", name, exc)
        raise PDFValidationError(f"'{name}' could not be read as a PDF.") from exc

    report = LoadReport(name=name, total_pages=page_count)
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception as exc:
            log.warning("Skipping unreadable page %s of %s: %s", page_number, name, exc)
            text = ""
        if not text:
            report.empty_pages.append(page_number)
            continue
        report.pages_with_text += 1
        documents.append(
            Document(
                page_content=text,
                metadata={"source": name, "page": page_number},
            )
        )
    return documents, report


def load_uploaded_files(
    files: Iterable[tuple[str, bytes]],
) -> tuple[list[Document], list[LoadReport], list[str]]:
    """Load multiple PDFs, returning extracted pages, reports, and per-file errors."""
    pages: list[Document] = []
    reports: list[LoadReport] = []
    errors: list[str] = []
    for name, data in files:
        try:
            extracted, report = extract_pages(name, data)
        except PDFValidationError as exc:
            errors.append(str(exc))
            continue
        pages.extend(extracted)
        reports.append(report)
    return pages, reports, errors


def read_binary(file_object: BinaryIO) -> bytes:
    """Read an uploaded binary file and restore its original position."""
    data = file_object.read()
    file_object.seek(0)
    return data


def chunk_documents(
    pages: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split page documents while retaining their source and page metadata."""
    size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk_size must be positive and chunk_overlap must be smaller.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    counters: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        key = (chunk.metadata["source"], chunk.metadata["page"])
        counters[key] = counters.get(key, 0) + 1
        chunk.metadata["chunk_id"] = f"{key[0]}::p{key[1]}::c{counters[key]}"
    return chunks

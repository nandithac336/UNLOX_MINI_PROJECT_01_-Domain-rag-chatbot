"""Environment-backed configuration for DocuChat."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))
MAX_FILES = int(os.getenv("MAX_FILES", "10"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
INDEX_DIR = Path(
    os.getenv("INDEX_DIR", str(BASE_DIR / "vector_store" / "saved_index"))
)
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.20"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_MODELS = {
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
}
LLM_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
}
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "4"))
FEEDBACK_FILE = Path(os.getenv("FEEDBACK_FILE", str(BASE_DIR / "feedback.csv")))

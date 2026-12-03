"""Retrieve relevant PDF passages and generate answers grounded in those passages."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

import config
import prompt
import vector_store

log = logging.getLogger(__name__)

_INJECTION = re.compile(
    r"ignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)"
    r"\s+(?:instructions?|rules?|prompts?)|"
    r"disregard\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)"
    r"\s+(?:instructions?|rules?|prompts?)|"
    r"forget\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)"
    r"\s+(?:instructions?|rules?|prompts?)|"
    r"you\s+are\s+now\s+|reveal\s+(?:your\s+)?(?:system\s+)?prompt|"
    r"act\s+as\s+(?:a\s+|an\s+)?(?:different|new)",
    re.IGNORECASE,
)


@dataclass
class Source:
    """A cited document page and its best matching excerpt."""

    document: str
    page: int
    score: float
    snippet: str


@dataclass
class RAGResult:
    """Answer and retrieval metadata returned to the UI."""

    answer: str
    sources: list[Source] = field(default_factory=list)
    standalone_question: str = ""
    grounded: bool = True
    latency_s: float = 0.0
    error: str | None = None


def get_llm(provider: str | None = None, model: str | None = None) -> Any:
    """Create the selected chat model with provider imports loaded only on demand."""
    selected_provider = (provider or config.LLM_PROVIDER).lower()
    if selected_provider not in config.LLM_MODELS:
        raise ValueError(
            f"Unknown provider '{selected_provider}'. Choose from {list(config.LLM_MODELS)}."
        )
    key_name = config.LLM_KEY_ENV[selected_provider]
    if not os.getenv(key_name):
        raise RuntimeError(f"Missing {key_name}. Add it to your .env file.")
    selected_model = model or config.LLM_MODELS[selected_provider]
    if selected_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=selected_model, temperature=config.TEMPERATURE)
    if selected_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=selected_model,
            temperature=config.TEMPERATURE,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=selected_model, temperature=config.TEMPERATURE)


def sanitize_chunk(text: str) -> str:
    """Neutralize context delimiters and common injection phrases in retrieved data."""
    text = re.sub(
        r"</?context\b[^>]*>",
        "[escaped context tag]",
        text,
        flags=re.IGNORECASE,
    )
    if _INJECTION.search(text):
        log.warning("Removed a possible prompt-injection phrase from retrieved text.")
        return _INJECTION.sub("[removed instruction]", text)
    return text


def format_context(hits: list[tuple[Document, float]]) -> str:
    """Format sanitized excerpts with their exact PDF citation labels."""
    blocks = []
    for document, _score in hits:
        label = f"[{document.metadata['source']}, p.{document.metadata['page']}]"
        blocks.append(
            f"{sanitize_chunk(label)}\n{sanitize_chunk(document.page_content)}"
        )
    return "\n\n---\n\n".join(blocks)


def build_sources(hits: list[tuple[Document, float]]) -> list[Source]:
    """Return the highest-scoring excerpt for each unique document page."""
    best: dict[tuple[str, int], Source] = {}
    for document, score in hits:
        key = (document.metadata["source"], document.metadata["page"])
        if key not in best or score > best[key].score:
            snippet = document.page_content.strip().replace("\n", " ")
            best[key] = Source(
                document=key[0],
                page=key[1],
                score=round(score, 3),
                snippet=snippet[:300] + ("..." if len(snippet) > 300 else ""),
            )
    return sorted(best.values(), key=lambda source: source.score, reverse=True)


def _response_text(response: Any) -> str:
    content = response.content if hasattr(response, "content") else str(response)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


class RAGPipeline:
    """Coordinate relevance-gated retrieval and grounded answer generation."""

    def __init__(
        self,
        index: Any,
        llm: Any | None = None,
        llm_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.index = index
        self.llm = llm
        self.llm_factory = llm_factory

    def condense_question(self, question: str, history: list[dict[str, str]]) -> str:
        """Rewrite a follow-up when chat history and an LLM are available."""
        if not history or self.llm is None:
            return question
        recent_messages = history[-2 * config.HISTORY_TURNS :]
        history_text = "\n".join(
            f"{message.get('role', 'user').capitalize()}: "
            f"{message.get('content', '')[:500]}"
            for message in recent_messages
        )
        try:
            response = self.llm.invoke(
                [
                    HumanMessage(
                        content=prompt.CONDENSE_TEMPLATE.format(
                            history=history_text,
                            question=question,
                        )
                    )
                ]
            )
            return _response_text(response).strip('"') or question
        except Exception as exc:
            log.warning("Question rewriting failed; using the original question: %s", exc)
            return question

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        min_score: float | None = None,
        sources: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve chunks that meet the configured similarity threshold."""
        return vector_store.search(
            self.index,
            question,
            k=config.TOP_K if k is None else k,
            min_score=config.MIN_RELEVANCE if min_score is None else min_score,
            sources=sources,
        )

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        k: int | None = None,
        min_score: float | None = None,
        sources: list[str] | None = None,
    ) -> RAGResult:
        """Answer a question, returning the exact fallback when retrieval is irrelevant."""
        started = time.perf_counter()
        question = question.strip()
        if not question:
            return RAGResult(
                prompt.FALLBACK_MESSAGE,
                standalone_question=question,
                grounded=False,
                latency_s=time.perf_counter() - started,
            )

        hits = self.retrieve(question, k, min_score, sources)
        if not hits:
            return RAGResult(
                prompt.FALLBACK_MESSAGE,
                standalone_question=question,
                grounded=False,
                latency_s=time.perf_counter() - started,
            )

        if self.llm is None and self.llm_factory is not None:
            try:
                self.llm = self.llm_factory()
            except Exception as exc:
                log.exception("Could not initialize the language model.")
                return RAGResult(
                    "Sorry, the language model is not configured correctly.",
                    standalone_question=question,
                    grounded=False,
                    latency_s=time.perf_counter() - started,
                    error=str(exc),
                )

        standalone_question = self.condense_question(question, history or [])
        if standalone_question != question:
            rewritten_hits = self.retrieve(
                standalone_question, k, min_score, sources
            )
            if rewritten_hits:
                hits = rewritten_hits
            else:
                standalone_question = question

        sources_found = build_sources(hits)
        if self.llm is None:
            return RAGResult(
                "(retrieval only - no LLM configured)",
                sources_found,
                standalone_question,
                latency_s=time.perf_counter() - started,
            )

        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=prompt.SYSTEM_PROMPT),
                    HumanMessage(
                        content=prompt.ANSWER_TEMPLATE.format(
                            context=format_context(hits),
                            question=standalone_question,
                        )
                    ),
                ]
            )
            answer = _response_text(response)
        except Exception as exc:
            log.exception("Language model request failed.")
            return RAGResult(
                "Sorry, the language model request failed. Please try again.",
                standalone_question=standalone_question,
                grounded=False,
                latency_s=time.perf_counter() - started,
                error=str(exc),
            )

        refused = prompt.FALLBACK_MESSAGE.casefold() in answer.casefold()
        return RAGResult(
            answer=answer,
            sources=[] if refused else sources_found,
            standalone_question=standalone_question,
            grounded=not refused,
            latency_s=time.perf_counter() - started,
        )

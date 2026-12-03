"""Generate the DocuChat architecture diagram at docs/architecture.png."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent


def draw_box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    color: str,
) -> None:
    """Draw a labeled rounded rectangle."""
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=color,
            edgecolor="#1f3a5f",
            linewidth=1.4,
        )
    )
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#10243e",
    )


def draw_arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
) -> None:
    """Draw a directional arrow between pipeline steps."""
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "linewidth": 1.5, "color": "#1f3a5f"},
    )


def main() -> Path:
    """Render the indexing, query, refusal, and answer flows."""
    figure, axis = plt.subplots(figsize=(13, 6.4))
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 6.4)
    axis.axis("off")

    axis.text(
        6.5,
        6.05,
        "Domain-Specific RAG Chatbot - Architecture",
        ha="center",
        fontsize=14,
        weight="bold",
        color="#1f3a5f",
    )
    axis.text(
        0.2,
        5.35,
        "INDEXING (once per upload)",
        fontsize=10,
        weight="bold",
        color="#2a6f4f",
    )
    indexing_steps = [
        ("Upload PDFs\n(Streamlit)\ntype/size check", "#dbeafe"),
        ("pypdf extract\nper page\n+ metadata", "#dbeafe"),
        ("Clean +\nchunk 900/150\n(LangChain)", "#dbeafe"),
        ("Embed chunks\nMiniLM-L6-v2\n(normalized)", "#dbeafe"),
        ("FAISS index\n+ save to disk", "#bbf7d0"),
    ]
    for step, (label, color) in enumerate(indexing_steps):
        x = 0.2 + step * 2.55
        draw_box(axis, x, 3.9, 2.0, 1.2, label, color)
        if step:
            draw_arrow(axis, (x - 0.55, 4.5), (x, 4.5))

    axis.text(
        0.2,
        3.3,
        "QUERYING (every question)",
        fontsize=10,
        weight="bold",
        color="#9a3412",
    )
    query_steps = [
        ("User question\n+ chat history", "#fde68a"),
        ("Rewrite follow-up\ninto standalone\nquestion (LLM)", "#fde68a"),
        ("Embed question\n+ FAISS top-k\ncosine search", "#fde68a"),
        ("Relevance gate\nscore >= threshold?\ndoc filter", "#fecaca"),
        ("Strict prompt +\ncontext -> LLM\n(Groq/Gemini/OpenAI)", "#fde68a"),
    ]
    for step, (label, color) in enumerate(query_steps):
        x = 0.2 + step * 2.55
        draw_box(axis, x, 1.8, 2.0, 1.2, label, color)
        if step:
            draw_arrow(axis, (x - 0.55, 2.4), (x, 2.4))

    draw_arrow(axis, (10.6, 3.9), (6.6, 3.0))
    draw_box(
        axis,
        0.2,
        0.2,
        5.6,
        0.95,
        "Refusal path: no chunk above threshold -> fixed fallback message\n"
        "(LLM is never called)",
        "#fee2e2",
    )
    draw_box(
        axis,
        6.2,
        0.2,
        6.6,
        0.95,
        "Answer + citations [file.pdf, p.N] + source snippets + latency\n"
        "+ feedback buttons + high-stakes disclaimer",
        "#bbf7d0",
    )
    draw_arrow(axis, (11.4, 1.8), (11.4, 1.15))
    draw_arrow(axis, (8.3, 1.8), (3.4, 1.15))

    output_path = ROOT / "docs" / "architecture.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    log.info("Saved %s", output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

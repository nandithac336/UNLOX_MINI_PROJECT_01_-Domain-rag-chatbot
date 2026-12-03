"""Evaluate retrieval and answer behavior against a labelled CSV question set."""

import env_bootstrap  # noqa: F401
import argparse
import csv
import logging
import statistics
from pathlib import Path

import config
import vector_store
from document_loader import chunk_documents, load_uploaded_files
from rag_pipeline import RAGPipeline, get_llm

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent


def _percentage(values: list[bool]) -> str:
    if not values:
        return "n/a"
    correct = sum(values)
    return f"{100 * correct / len(values):.0f}% ({correct}/{len(values)})"


def main() -> None:
    """Run the evaluation CLI and write detailed per-question results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-llm", action="store_true", help="Evaluate retrieval only.")
    parser.add_argument("--docs", default=str(ROOT / "documents"))
    parser.add_argument("--questions", default=str(ROOT / "tests" / "test_questions.csv"))
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--min-score", type=float, default=config.MIN_RELEVANCE)
    args = parser.parse_args()

    document_dir = Path(args.docs)
    question_file = Path(args.questions)
    files = [
        (path.name, path.read_bytes())
        for path in sorted(document_dir.glob("*.pdf"))
    ]
    if not files:
        parser.error(f"No PDF documents found in {document_dir}.")
    if not question_file.is_file():
        parser.error(f"Question CSV does not exist: {question_file}.")

    pages, _reports, errors = load_uploaded_files(files)
    if errors:
        parser.error("Could not load PDFs: " + "; ".join(errors))
    chunks = chunk_documents(pages)
    index = vector_store.build_index(chunks, vector_store.get_embeddings())
    pipeline = RAGPipeline(
        index,
        llm=None if args.no_llm else get_llm(),
    )

    with question_file.open(encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file))
    if not questions:
        parser.error(f"No evaluation questions found in {question_file}.")

    rows: list[dict[str, str | bool | float]] = []
    retrieval_hits: list[bool] = []
    keyword_matches: list[bool] = []
    refusal_results: list[bool] = []
    latencies: list[float] = []
    for row in questions:
        result = pipeline.ask(
            row["question"],
            k=args.k,
            min_score=args.min_score,
        )
        retrieved = [f"{source.document}, p.{source.page}" for source in result.sources]
        if row["category"] == "answerable":
            expected_source = f"{row['expected_source']}, p.{row['expected_page']}"
            hit = expected_source in retrieved
            retrieval_hits.append(hit)
            keyword_match = False
            if not args.no_llm:
                expected_keywords = [
                    word.strip().casefold()
                    for word in row.get("expected_keywords", "").split("|")
                    if word.strip()
                ]
                keyword_match = any(
                    keyword in result.answer.casefold() for keyword in expected_keywords
                )
                keyword_matches.append(keyword_match)
            correct: bool = hit and (keyword_match if not args.no_llm else True)
        else:
            hit = False
            keyword_match = False
            refused = not result.grounded
            refusal_results.append(refused)
            correct = refused
        latencies.append(result.latency_s)
        rows.append(
            {
                **row,
                "retrieved_sources": " | ".join(retrieved) or "none",
                "retrieval_hit": hit,
                "keyword_match": keyword_match,
                "correct": correct,
                "answer": result.answer.replace("\n", " "),
                "latency_s": round(result.latency_s, 2),
            }
        )

    output_path = ROOT / "tests" / "evaluation_results.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n## Evaluation summary")
    print(f"- Retrieval hit-rate @k={args.k}: {_percentage(retrieval_hits)}")
    if keyword_matches:
        print(f"- Answer keyword match: {_percentage(keyword_matches)}")
    print(f"- Correct refusal on unavailable questions: {_percentage(refusal_results)}")
    print(
        f"- Mean latency: {statistics.mean(latencies):.2f}s "
        f"(max {max(latencies):.2f}s)"
    )
    print(f"\nDetailed results: {output_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

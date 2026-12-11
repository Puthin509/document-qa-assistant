"""Measure retrieval and answer quality against a small hand-checked set."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rag import config
from src.rag.llm import LLMUnavailableError
from src.rag.pipeline import EmptyVectorStoreError, ask
from src.rag.prompts import REFUSAL_SENTENCE
from src.rag.retriever import retrieve
from src.rag.vector_store import count

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _keyword_score(answer: str, keywords: list[str], is_refusal: bool) -> float:
    """Return the fraction of expected terms found in the generated answer."""
    if not keywords:
        return float(is_refusal)
    answer_lower = answer.lower()
    return sum(keyword.lower() in answer_lower for keyword in keywords) / len(keywords)


def _reciprocal_rank(sources: list[dict[str, Any]], expected_source: str | None) -> float:
    """Return reciprocal rank for the first chunk from the expected file."""
    if not expected_source:
        return 0.0
    for rank, source in enumerate(sources, start=1):
        if source["source"].lower() == expected_source.lower():
            return 1.0 / rank
    return 0.0


def evaluate(top_k: int = config.EVALUATION_TOP_K) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run the evaluation questions and calculate summary metrics."""
    if count() == 0:
        raise EmptyVectorStoreError("The document index is empty. Run `python scripts/ingest.py` first.")
    questions = json.loads(config.EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in questions:
        started = time.perf_counter()
        result = ask(item["question"], top_k=top_k, allow_fallback=False)
        latency = time.perf_counter() - started
        answer = str(result["answer"])
        sources = result["sources"]
        expected_source = item.get("expected_source")
        source_names = [source["source"] for source in sources]
        is_refusal = REFUSAL_SENTENCE.lower() in answer.lower()
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "generated_answer": answer,
                "expected_source": expected_source,
                "retrieved_sources": "; ".join(source_names),
                "retrieval_hit": (
                    any(name.lower() == expected_source.lower() for name in source_names)
                    if expected_source
                    else None
                ),
                "keyword_score": _keyword_score(answer, item.get("keywords", []), is_refusal),
                "latency_seconds": latency,
                "manual_grade": "",
                "reciprocal_rank": _reciprocal_rank(sources, expected_source),
                "question_type": item["type"],
                "refusal_correct": is_refusal if item["type"] == "unanswerable" else None,
            }
        )

    frame = pd.DataFrame(rows)
    answerable = frame[frame["expected_source"].notna()]
    unanswerable = frame[frame["question_type"] == "unanswerable"]
    metrics = {
        "retrieval_hit_rate": float(answerable["retrieval_hit"].mean()) if not answerable.empty else 0.0,
        "mrr": float(answerable["reciprocal_rank"].mean()) if not answerable.empty else 0.0,
        "keyword_score": float(frame["keyword_score"].mean()) if not frame.empty else 0.0,
        "refusal_accuracy": float(unanswerable["refusal_correct"].mean()) if not unanswerable.empty else 0.0,
        "average_latency_seconds": float(frame["latency_seconds"].mean()) if not frame.empty else 0.0,
    }
    return frame, metrics


def evaluate_retrieval(top_k: int = config.EVALUATION_TOP_K) -> tuple[pd.DataFrame, dict[str, float]]:
    """Measure source retrieval without requiring the local language model."""
    if count() == 0:
        raise EmptyVectorStoreError("The document index is empty. Run `python scripts/ingest.py` first.")
    questions = json.loads(config.EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in questions:
        started = time.perf_counter()
        sources = retrieve(item["question"], top_k=top_k)
        latency = time.perf_counter() - started
        expected_source = item.get("expected_source")
        source_names = [source["source"] for source in sources]
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "generated_answer": "",
                "expected_source": expected_source,
                "retrieved_sources": "; ".join(source_names),
                "retrieval_hit": (
                    any(name.lower() == expected_source.lower() for name in source_names)
                    if expected_source
                    else None
                ),
                "keyword_score": None,
                "latency_seconds": latency,
                "manual_grade": "",
                "reciprocal_rank": _reciprocal_rank(sources, expected_source),
                "question_type": item["type"],
                "refusal_correct": None,
            }
        )

    frame = pd.DataFrame(rows)
    answerable = frame[frame["expected_source"].notna()]
    metrics = {
        "retrieval_hit_rate": float(answerable["retrieval_hit"].mean()) if not answerable.empty else 0.0,
        "mrr": float(answerable["reciprocal_rank"].mean()) if not answerable.empty else 0.0,
        "average_latency_seconds": float(frame["latency_seconds"].mean()) if not frame.empty else 0.0,
    }
    return frame, metrics


def main() -> None:
    """Write detailed CSV and concise Markdown metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=config.EVALUATION_TOP_K)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Measure source ranking without calling Ollama.",
    )
    arguments = parser.parse_args()
    if arguments.top_k <= 0:
        parser.error("--top-k must be greater than zero.")
    try:
        if arguments.retrieval_only:
            frame, metrics = evaluate_retrieval(arguments.top_k)
        else:
            frame, metrics = evaluate(arguments.top_k)
    except (LLMUnavailableError, EmptyVectorStoreError, OSError, json.JSONDecodeError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

    config.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.EVAL_RESULTS_DIR / "results.csv"
    summary_path = config.EVAL_RESULTS_DIR / "summary.md"
    frame[
        [
            "id",
            "question",
            "expected_answer",
            "generated_answer",
            "expected_source",
            "retrieved_sources",
            "retrieval_hit",
            "keyword_score",
            "latency_seconds",
            "manual_grade",
        ]
    ].to_csv(csv_path, index=False)
    if arguments.retrieval_only:
        summary = (
            "# Retrieval-only evaluation summary\n\n"
            f"Top-k: {arguments.top_k}; questions: {len(frame)}. Ollama was not called, so "
            "keyword score, refusal accuracy, generated answers, and end-to-end latency are unavailable.\n\n"
            "| Metric | Result |\n|---|---:|\n"
            f"| Retrieval hit rate @ {arguments.top_k} | {metrics['retrieval_hit_rate']:.3f} |\n"
            f"| MRR (answerable questions) | {metrics['mrr']:.3f} |\n"
            f"| Average retrieval latency (seconds) | {metrics['average_latency_seconds']:.3f} |\n"
        )
    else:
        summary = (
            "# Evaluation summary\n\n"
            f"Top-k: {arguments.top_k}; questions: {len(frame)}.\n\n"
            "| Metric | Result |\n|---|---:|\n"
            f"| Retrieval hit rate @ {arguments.top_k} | {metrics['retrieval_hit_rate']:.3f} |\n"
            f"| MRR (answerable questions) | {metrics['mrr']:.3f} |\n"
            f"| Mean keyword score | {metrics['keyword_score']:.3f} |\n"
            f"| Refusal accuracy | {metrics['refusal_accuracy']:.3f} |\n"
            f"| Average latency (seconds) | {metrics['average_latency_seconds']:.2f} |\n\n"
            "Keyword score is the fraction of expected keywords found in the answer; refusal accuracy "
            "is measured only on unanswerable questions. Latency includes retrieval and generation.\n"
        )
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)
    logger.info("Wrote %s and %s", csv_path, summary_path)


if __name__ == "__main__":
    main()

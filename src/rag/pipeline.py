"""Connect retrieval, prompting, and local answer generation."""

import re
from collections.abc import Iterator
from typing import Any

from src.rag import config
from src.rag.llm import LLMUnavailableError, generate, generate_stream
from src.rag.prompts import REFUSAL_SENTENCE, build_prompt
from src.rag.retriever import retrieve
from src.rag.vector_store import count


class EmptyVectorStoreError(RuntimeError):
    """Raised when no documents have been indexed."""


_FALLBACK_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with",
}
_FALLBACK_TEMPORAL_WORDS = {"after", "before", "following", "later", "since", "then", "until"}


def _best_matching_sentence(
    question: str,
    sources: list[dict[str, Any]],
) -> str | None:
    """Select a sentence with enough query terms to support an extractive answer."""
    if not sources:
        return None

    question_words = set(re.findall(r"[a-z0-9]+", question.casefold())) - _FALLBACK_STOP_WORDS
    temporal_words = question_words & _FALLBACK_TEMPORAL_WORDS
    candidates: list[tuple[int, int, float, int, str]] = []
    for source_rank, source in enumerate(sources):
        text = re.sub(r"(?m)^\s*=+.*?=+\s*$", "", str(source["text"]))
        for sentence in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence_words = set(re.findall(r"[a-z0-9]+", sentence.casefold()))
            overlap = len(question_words & sentence_words)
            candidates.append(
                (
                    len(temporal_words & sentence_words),
                    overlap,
                    float(source.get("score", 0.0)),
                    -source_rank,
                    sentence,
                )
            )

    if not candidates:
        return None

    best_candidate = max(candidates, key=lambda candidate: candidate[:4])
    if best_candidate[1] < config.FALLBACK_MIN_QUERY_TERM_MATCHES:
        return None
    return best_candidate[4].rstrip(" .!?")


def _fallback_answer(question: str, sources: list[dict[str, Any]]) -> str:
    """Return one relevant source sentence when Ollama cannot answer."""
    answer = _best_matching_sentence(question, sources)
    if answer is None:
        return "Ollama is unavailable, and no matching answer sentence was found."
    return f"{answer} (extractive fallback; Ollama is unavailable)."


def _stream_answer(
    messages: list[dict[str, str]],
    question: str,
    sources: list[dict[str, Any]],
    allow_fallback: bool,
) -> Iterator[str]:
    """Stream Ollama output, falling back only if it fails before its first token."""
    yielded_token = False
    try:
        for token in generate_stream(messages):
            yielded_token = True
            yield token
    except LLMUnavailableError:
        if yielded_token or not allow_fallback:
            raise
        yield _fallback_answer(question, sources)


def ask(
    question: str,
    top_k: int | None = None,
    stream: bool = False,
    allow_fallback: bool = True,
) -> dict[str, str | Iterator[str] | list[dict[str, Any]]]:
    """Answer a question from the index and return its evidence."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a question before submitting.")
    if count() == 0:
        raise EmptyVectorStoreError("The document index is empty. Run `python scripts/ingest.py` first.")
    sources = retrieve(cleaned_question, config.TOP_K if top_k is None else top_k)
    messages = build_prompt(cleaned_question, sources)
    answer: str | Iterator[str]
    if stream:
        answer = _stream_answer(messages, cleaned_question, sources, allow_fallback)
    else:
        try:
            answer = generate(messages)
            if answer.strip() == REFUSAL_SENTENCE and allow_fallback:
                extracted_answer = _best_matching_sentence(cleaned_question, sources)
                if extracted_answer is not None:
                    answer = f"{extracted_answer} (extracted from retrieved evidence)."
        except LLMUnavailableError:
            if not allow_fallback:
                raise
            answer = _fallback_answer(cleaned_question, sources)
    return {"answer": answer, "sources": sources}

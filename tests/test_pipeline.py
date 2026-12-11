"""Tests for pipeline input and empty-index errors."""

import pytest

from src.rag import pipeline
from src.rag.llm import LLMUnavailableError
from src.rag.pipeline import EmptyVectorStoreError


def _sample_sources() -> list[dict[str, object]]:
    return [
        {
            "text": "Chandrayaan-3 achieved a soft landing on the Moon.",
            "source": "chandrayaan_3.txt",
            "page": None,
            "chunk_index": 0,
            "score": 0.9,
        }
    ]


def test_ask_rejects_empty_question() -> None:
    with pytest.raises(ValueError, match="Please enter a question"):
        pipeline.ask("   ")


def test_ask_reports_empty_vector_store(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "count", lambda: 0)

    with pytest.raises(EmptyVectorStoreError, match="python scripts/ingest.py"):
        pipeline.ask("A valid question")


def test_ask_uses_sentence_fallback_when_ollama_is_unavailable(monkeypatch) -> None:
    sources = _sample_sources()
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: sources)

    def fail_generation(messages: list[dict[str, str]]) -> str:
        raise LLMUnavailableError("Ollama is not running")

    monkeypatch.setattr(pipeline, "generate", fail_generation)

    response = pipeline.ask("What did Chandrayaan-3 achieve?")

    assert response["answer"] == (
        "Chandrayaan-3 achieved a soft landing on the Moon "
        "(extractive fallback; Ollama is unavailable)."
    )
    assert response["sources"] == sources


def test_ask_stream_uses_sentence_fallback_before_first_token(monkeypatch) -> None:
    sources = _sample_sources()
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: sources)

    def fail_generation(messages: list[dict[str, str]]):
        raise LLMUnavailableError("Ollama is not running")

    monkeypatch.setattr(pipeline, "generate_stream", fail_generation)

    response = pipeline.ask("What did Chandrayaan-3 achieve?", stream=True)
    answer = "".join(response["answer"])

    assert answer == (
        "Chandrayaan-3 achieved a soft landing on the Moon "
        "(extractive fallback; Ollama is unavailable)."
    )


def test_sentence_fallback_prefers_matching_temporal_evidence(monkeypatch) -> None:
    source = _sample_sources()[0]
    source["text"] = (
        "The lander touched down at 12:33 UTC. "
        "The lander was shut down at sunset twelve days after landing."
    )
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: [source])

    def fail_generation(messages: list[dict[str, str]]) -> str:
        raise LLMUnavailableError("Ollama is not running")

    monkeypatch.setattr(pipeline, "generate", fail_generation)

    response = pipeline.ask("What happened to the lander after it touched down?")

    assert str(response["answer"]).startswith(
        "The lander was shut down at sunset twelve days after landing "
    )


def test_ask_uses_matching_evidence_when_model_refuses(monkeypatch) -> None:
    source = _sample_sources()[0]
    source["text"] = (
        "The lander touched down at 12:33 UTC. "
        "The lander was shut down at sunset twelve days after landing."
    )
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: [source])
    monkeypatch.setattr(pipeline, "generate", lambda messages: pipeline.REFUSAL_SENTENCE)

    response = pipeline.ask("What happened to the lander after it touched down?")

    assert str(response["answer"]).startswith(
        "The lander was shut down at sunset twelve days after landing "
    )
    assert "extracted from retrieved evidence" in response["answer"]


def test_ask_stream_does_not_replace_a_partially_streamed_answer(monkeypatch) -> None:
    sources = _sample_sources()
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: sources)

    def fail_after_one_token(messages: list[dict[str, str]]):
        yield "Partial answer"
        raise LLMUnavailableError("Connection dropped")

    monkeypatch.setattr(pipeline, "generate_stream", fail_after_one_token)

    response = pipeline.ask("What did Chandrayaan-3 achieve?", stream=True)
    answer = iter(response["answer"])

    assert next(answer) == "Partial answer"
    with pytest.raises(LLMUnavailableError, match="Connection dropped"):
        next(answer)


def test_ask_can_disable_fallback_for_evaluation(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "count", lambda: 1)
    monkeypatch.setattr(pipeline, "retrieve", lambda question, top_k: _sample_sources())

    def fail_generation(messages: list[dict[str, str]]) -> str:
        raise LLMUnavailableError("Ollama is not running")

    monkeypatch.setattr(pipeline, "generate", fail_generation)

    with pytest.raises(LLMUnavailableError, match="Ollama is not running"):
        pipeline.ask("A valid question", allow_fallback=False)

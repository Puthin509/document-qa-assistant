"""Tests for grounded prompt construction."""

from src.rag.prompts import REFUSAL_SENTENCE, build_prompt


def test_prompt_contains_question_context_and_refusal_rule() -> None:
    messages = build_prompt(
        "When was it launched?",
        [{"source": "chandrayaan_3.txt", "text": "It launched on 14 July 2023."}],
    )

    assert messages[0]["role"] == "system"
    assert REFUSAL_SENTENCE in messages[0]["content"]
    assert "ONLY from the provided context" in messages[0]["content"]
    assert "Check every evidence passage for a direct answer" in messages[0]["content"]
    assert "exactly one concise sentence" in messages[0]["content"]
    assert "do not quote or list passages" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "When was it launched?" in messages[1]["content"]
    assert "It launched on 14 July 2023." in messages[1]["content"]
    assert "[1]" not in messages[1]["content"]
    assert "chandrayaan_3.txt" not in messages[1]["content"]

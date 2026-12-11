"""Tests for chunk splitting and metadata."""

from src.rag.chunker import chunk_documents


def test_chunks_respect_max_size_and_include_metadata() -> None:
    document = {
        "text": "A useful sentence about a spacecraft. " * 120,
        "source": "mission.txt",
        "title": "Mission",
        "page": None,
    }

    chunks = chunk_documents([document], chunk_size=200, chunk_overlap=40)

    assert chunks
    assert all(len(chunk["text"]) <= 200 for chunk in chunks)
    assert chunks[0]["chunk_id"] == "mission.txt::0"
    assert chunks[1]["chunk_id"] == "mission.txt::1"
    assert all(chunk["source"] == "mission.txt" for chunk in chunks)
    assert all(chunk["title"] == "Mission" for chunk in chunks)
    assert all(chunk["page"] is None for chunk in chunks)


def test_chunks_have_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_documents(
        [{"text": text, "source": "words.txt", "title": "Words", "page": None}],
        chunk_size=100,
        chunk_overlap=25,
    )

    assert len(chunks) > 1
    assert chunks[0]["text"][-15:] in chunks[1]["text"]


def test_very_short_chunks_are_dropped() -> None:
    chunks = chunk_documents(
        [{"text": "A tiny file.", "source": "tiny.txt", "title": "Tiny", "page": None}]
    )

    assert chunks == []

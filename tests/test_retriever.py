"""Tests for similarity ranking using an isolated temporary Chroma collection."""

import chromadb

from src.rag import retriever, vector_store


def test_retriever_ranks_relevant_chunk_first(tmp_path, monkeypatch) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "test_chroma"))
    collection = client.create_collection(
        name="retriever_test",
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=["relevant", "unrelated", "somewhat_relevant"],
        documents=["Chandrayaan-3 launched in July.", "A recipe for bread.", "India's lunar mission."],
        metadatas=[
            {"source": "chandrayaan.txt", "page": -1, "chunk_index": 0},
            {"source": "bread.txt", "page": -1, "chunk_index": 0},
            {"source": "isro.txt", "page": -1, "chunk_index": 0},
        ],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]],
    )
    monkeypatch.setattr(vector_store, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_texts", lambda texts: [[1.0, 0.0]])

    results = retriever.retrieve("When was Chandrayaan-3 launched?", top_k=3)

    assert results[0]["source"] == "chandrayaan.txt"
    assert 0.0 <= results[0]["score"] <= 1.0
    assert results[0]["score"] > results[1]["score"]


def test_add_chunks_upserts_without_duplicates(tmp_path, monkeypatch) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "upsert_chroma"))
    collection = client.create_collection(
        name="upsert_test",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vector_store, "get_collection", lambda: collection)
    chunk = {
        "chunk_id": "mission.txt::0",
        "text": "Updated mission details for retrieval.",
        "source": "mission.txt",
        "title": "Mission",
        "page": None,
        "chunk_index": 0,
    }

    vector_store.add_chunks([chunk], [[1.0, 0.0]])
    vector_store.add_chunks([chunk], [[1.0, 0.0]])

    assert collection.count() == 1
    assert collection.get(include=["documents"])["documents"] == [
        "Updated mission details for retrieval."
    ]


def test_reset_collection_removes_existing_chunks(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(vector_store.config, "CHROMA_DIR", tmp_path)
    monkeypatch.setattr(vector_store.config, "COLLECTION_NAME", "reset_test")
    vector_store.get_collection.cache_clear()
    vector_store.get_client.cache_clear()

    try:
        collection = vector_store.get_collection()
        collection.add(
            ids=["old"],
            documents=["An old indexed chunk."],
            embeddings=[[1.0, 0.0]],
        )
        vector_store.reset_collection()

        assert vector_store.count() == 0
    finally:
        vector_store.get_collection.cache_clear()
        vector_store.get_client.cache_clear()

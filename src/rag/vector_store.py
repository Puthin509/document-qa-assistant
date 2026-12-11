"""Small persistence layer around a local ChromaDB collection."""

from functools import lru_cache
from typing import Any

import chromadb

from src.rag import config


@lru_cache(maxsize=1)
def get_client() -> chromadb.PersistentClient:
    """Return the persistent local Chroma client."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


@lru_cache(maxsize=1)
def get_collection() -> Any:
    """Return the project's cosine-distance collection."""
    return get_client().get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection() -> None:
    """Replace the current collection with an empty one."""
    client = get_client()
    if any(collection.name == config.COLLECTION_NAME for collection in client.list_collections()):
        client.delete_collection(config.COLLECTION_NAME)
    get_collection.cache_clear()
    get_collection()


def add_chunks(chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> None:
    """Upsert chunks in batches, preserving source text for display."""
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding.")
    collection = get_collection()
    for start in range(0, len(chunks), config.CHROMA_BATCH_SIZE):
        batch = chunks[start : start + config.CHROMA_BATCH_SIZE]
        batch_embeddings = embeddings[start : start + config.CHROMA_BATCH_SIZE]
        collection.upsert(
            ids=[str(chunk["chunk_id"]) for chunk in batch],
            documents=[str(chunk["text"]) for chunk in batch],
            embeddings=batch_embeddings,
            metadatas=[
                {
                    "source": str(chunk["source"]),
                    "title": str(chunk["title"]),
                    "page": int(chunk["page"]) if chunk.get("page") is not None else -1,
                    "chunk_index": int(chunk["chunk_index"]),
                }
                for chunk in batch
            ],
        )


def query(query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
    """Return nearest chunks and their cosine distances."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    result = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count()),
        include=["documents", "metadatas", "distances"],
    )
    rows: list[dict[str, Any]] = []
    for text, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        rows.append({"text": text, "metadata": metadata, "distance": float(distance)})
    return rows


def count() -> int:
    """Return the number of indexed chunks."""
    return int(get_collection().count())


def indexed_sources() -> list[str]:
    """Return distinct source filenames present in the collection."""
    if count() == 0:
        return []
    records = get_collection().get(include=["metadatas"])
    return sorted({str(metadata["source"]) for metadata in records["metadatas"]})

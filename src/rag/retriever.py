"""Retrieve the most relevant chunks for a question."""

from typing import Any

from src.rag import config
from src.rag.embedder import embed_texts
from src.rag.vector_store import query


def retrieve(question: str, top_k: int = config.TOP_K) -> list[dict[str, Any]]:
    """Find relevant chunks and convert cosine distances to similarity scores."""
    rows = query(embed_texts([question])[0], top_k)
    retrieved: list[dict[str, Any]] = []
    for row in rows:
        metadata = row["metadata"]
        score = round(max(0.0, min(1.0, 1.0 - row["distance"])), 3)
        if score < config.MIN_SCORE:
            continue
        page = int(metadata["page"])
        retrieved.append(
            {
                "text": row["text"],
                "source": metadata["source"],
                "page": page if page > 0 else None,
                "chunk_index": int(metadata["chunk_index"]),
                "score": score,
            }
        )
    return sorted(retrieved, key=lambda item: item["score"], reverse=True)

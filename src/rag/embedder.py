"""Create normalized sentence-transformer embeddings."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.rag import config


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """Load and reuse the configured embedding model."""
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_texts(texts: list[str], show_progress: bool = False) -> list[list[float]]:
    """Encode text into normalized vectors."""
    if not texts:
        return []
    embeddings = load_embedding_model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        batch_size=config.EMBEDDING_BATCH_SIZE,
    )
    return embeddings.tolist()


def embed_chunks(chunks: list[dict[str, object]], show_progress: bool = False) -> list[list[float]]:
    """Embed chunk text with its title so topic context is searchable."""
    titled_texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
    return embed_texts(titled_texts, show_progress=show_progress)

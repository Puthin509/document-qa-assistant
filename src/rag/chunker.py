"""Split loaded documents into metadata-rich text chunks."""

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag import config


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split each source page into stable, searchable chunks."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[dict[str, Any]] = []
    source_indexes: dict[str, int] = {}
    for document in documents:
        source = str(document["source"])
        # 800 characters stay near MiniLM's ~256-token limit; overlap reduces answer cut-offs.
        for text in splitter.split_text(str(document["text"])):
            text = text.strip()
            if len(text) < config.MIN_CHUNK_LENGTH:
                continue
            chunk_index = source_indexes.get(source, 0)
            source_indexes[source] = chunk_index + 1
            chunks.append(
                {
                    "text": text,
                    "source": source,
                    "title": str(document["title"]),
                    "page": document.get("page"),
                    "chunk_index": chunk_index,
                    "chunk_id": f"{source}::{chunk_index}",
                }
            )
    return chunks

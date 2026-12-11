"""Load, split, embed, and index local documents."""

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rag import config
from src.rag.chunker import chunk_documents
from src.rag.embedder import embed_chunks
from src.rag.loader import load_documents
from src.rag.vector_store import add_chunks, reset_collection

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    """Run a complete ingestion pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Clear the existing collection first.")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    arguments = parser.parse_args()
    started = time.perf_counter()
    if arguments.reset:
        reset_collection()

    documents = load_documents()
    if not documents:
        parser.error(f"No readable source documents found in {config.RAW_DIR}")
    chunks = chunk_documents(documents, arguments.chunk_size, arguments.chunk_overlap)
    if not chunks:
        parser.error("No chunks were created. Check that the source documents contain enough text.")
    embeddings = embed_chunks(chunks, show_progress=True)
    add_chunks(chunks, embeddings)
    average_length = sum(len(chunk["text"]) for chunk in chunks) / len(chunks)
    elapsed = time.perf_counter() - started

    logger.info(
        "Ingested %s loaded pages/files into %s chunks (average %.1f characters) in %.1f seconds.",
        len(documents),
        len(chunks),
        average_length,
        elapsed,
    )
    print(f"Ingestion complete: {len(documents)} documents, {len(chunks)} chunks, {elapsed:.1f} seconds.")


if __name__ == "__main__":
    main()

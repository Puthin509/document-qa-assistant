"""Load plain text, Markdown, and PDF files from the raw data folder."""

import logging
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.rag import config

logger = logging.getLogger(__name__)


def _title_from_text(text: str, fallback: str) -> str:
    """Use the first non-empty line as a document title."""
    for line in text.splitlines():
        if line.strip():
            return line.strip().lstrip("# ").strip()
    return Path(fallback).stem.replace("_", " ").title()


def _load_text_file(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 text or Markdown file."""
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        logger.warning("Skipping empty file: %s", path.name)
        return []
    return [{"text": text, "source": path.name, "page": None, "title": _title_from_text(text, path.name)}]


def _load_pdf_file(path: Path) -> list[dict[str, Any]]:
    """Read non-empty PDF pages while retaining their page numbers."""
    documents: list[dict[str, Any]] = []
    reader = PdfReader(str(path))
    for page_number, pdf_page in enumerate(reader.pages, start=1):
        text = (pdf_page.extract_text() or "").strip()
        if not text:
            logger.warning("Skipping empty page %s in %s", page_number, path.name)
            continue
        documents.append(
            {
                "text": text,
                "source": path.name,
                "page": page_number,
                "title": _title_from_text(text, path.name),
            }
        )
    if not documents:
        logger.warning("Skipping PDF with no extractable text: %s", path.name)
    return documents


def load_documents(raw_dir: Path = config.RAW_DIR) -> list[dict[str, Any]]:
    """Load supported files in a stable order."""
    loaded: list[dict[str, Any]] = []
    if not raw_dir.exists():
        logger.warning("Raw data folder does not exist: %s", raw_dir)
        return loaded

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            suffix = path.suffix.lower()
            if suffix in {".txt", ".md"}:
                loaded.extend(_load_text_file(path))
            elif suffix == ".pdf":
                loaded.extend(_load_pdf_file(path))
        except (OSError, ValueError, PdfReadError) as error:
            logger.warning("Could not read %s: %s", path.name, error)
    return loaded

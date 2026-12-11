"""Download plain-text ISRO articles from the MediaWiki API."""

import logging
import re
import sys
import time
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rag import config

ARTICLES = [
    "ISRO",
    "Chandrayaan-1",
    "Chandrayaan-2",
    "Chandrayaan-3",
    "Mars Orbiter Mission",
    "Aditya-L1",
    "Gaganyaan",
    "Polar Satellite Launch Vehicle",
    "Geosynchronous Satellite Launch Vehicle",
    "Vikram Sarabhai",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
NOISE_SECTIONS = re.compile(
    r"(?im)^\s*(?:==+\s*)?(?:References|External links|See also|Notes|Further reading)"
    r"(?:\s*==+)?\s*$"
)


def _safe_filename(title: str) -> str:
    """Convert an article title into a stable lowercase filename."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".txt"


def _clean_extract(text: str) -> str:
    """Remove noisy trailing sections and excessive blank lines."""
    match = NOISE_SECTIONS.search(text)
    if match:
        text = text[: match.start()]
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def download_article(title: str, raw_dir: Path = config.RAW_DIR) -> bool:
    """Fetch one plain-text article and save its title followed by the extract."""
    parameters = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "format": "json",
        "titles": title,
    }
    response = requests.get(
        config.WIKIPEDIA_API_URL,
        params=parameters,
        headers={"User-Agent": config.WIKIPEDIA_USER_AGENT},
        timeout=config.REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    pages = response.json()["query"]["pages"].values()
    page = next(iter(pages), None)
    if not page or "missing" in page:
        logger.warning("Wikipedia article not found: %s", title)
        return False
    extract = _clean_extract(str(page.get("extract", "")))
    if not extract:
        logger.warning("Wikipedia returned an empty extract: %s", title)
        return False
    actual_title = str(page.get("title", title))
    destination = raw_dir / _safe_filename(title)
    destination.write_text(f"{actual_title}\n\n{extract}\n", encoding="utf-8")
    logger.info("Saved %s", destination.name)
    return True


def main() -> None:
    """Download all configured articles, keeping any previously saved files."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for title in ARTICLES:
        try:
            downloaded += int(download_article(title))
            time.sleep(config.WIKIPEDIA_REQUEST_PAUSE_SECONDS)
        except (requests.ConnectionError, requests.Timeout) as error:
            logger.error(
                "Could not download %s (%s). Check your internet connection; stopping downloads and keeping existing files.",
                title,
                error,
            )
            break
        except requests.RequestException as error:
            logger.error("Could not download %s: %s", title, error)
        except (KeyError, ValueError) as error:
            logger.error("Could not read the Wikipedia response for %s: %s", title, error)
    available = sum(1 for path in config.RAW_DIR.iterdir() if path.suffix.lower() in {".txt", ".md", ".pdf"})
    logger.info("Downloaded %s articles; %s supported documents are now available.", downloaded, available)


if __name__ == "__main__":
    main()

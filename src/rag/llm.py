"""Generate grounded answers with a local Ollama model."""

from collections.abc import Iterator
from typing import Any

import ollama

from src.rag import config


class LLMUnavailableError(RuntimeError):
    """Raised when Ollama cannot serve the configured local model."""


def _friendly_error(error: Exception) -> LLMUnavailableError:
    """Create one helpful message for service and model availability failures."""
    return LLMUnavailableError(
        f"Ollama is unavailable or model '{config.OLLAMA_MODEL}' is missing. "
        f"Start Ollama, then run `ollama pull {config.OLLAMA_MODEL}`. Details: {error}"
    )


def _raise_availability_error(error: Exception) -> None:
    """Translate Ollama and HTTP transport failures without hiding other bugs."""
    is_ollama_error = isinstance(error, (ollama.ResponseError, ConnectionError, OSError))
    is_http_error = error.__class__.__module__.startswith("httpx")
    if is_ollama_error or is_http_error:
        raise _friendly_error(error) from error


def _chat(messages: list[dict[str, str]], stream: bool = False) -> Any:
    """Call the Ollama chat API with the configured local inference options."""
    try:
        return ollama.chat(
            model=config.OLLAMA_MODEL,
            messages=messages,
            options={"temperature": config.OLLAMA_TEMPERATURE, "num_ctx": config.OLLAMA_NUM_CTX},
            stream=stream,
        )
    except Exception as error:
        _raise_availability_error(error)
        raise


def generate(messages: list[dict[str, str]]) -> str:
    """Generate a complete answer."""
    response = _chat(messages)
    return str(response["message"]["content"])


def generate_stream(messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield generated text tokens as Ollama produces them."""
    response = _chat(messages, stream=True)
    try:
        for part in response:
            token = part.get("message", {}).get("content", "")
            if token:
                yield str(token)
    except Exception as error:
        _raise_availability_error(error)
        raise

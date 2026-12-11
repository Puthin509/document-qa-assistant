# Project instructions

## Goal

Build a simple, local, open-source Retrieval-Augmented Generation (RAG) assistant that answers questions from Indian space exploration documents and shows its sources. Keep the pipeline easy to understand and explain.

## Code style

- Keep code simple and straightforward. It should look like a careful student or junior developer wrote it, not generated boilerplate.
- Use small functions that do one thing, descriptive names, and plain functions rather than classes unless state is really needed.
- Add comments only when they help explain why something is done (for example, chunk overlap, normalization, or prompt wording). Do not comment on every line, repeat code in comments, or write giant docstrings. A one-line docstring per module or function is enough.
- Do not use emojis in code, logs, or comments. Avoid over-engineering, unused abstractions, and unnecessary design patterns.
- Use `pathlib` for paths, type hints on function signatures, f-strings, and `logging` rather than scattered `print` calls in pipeline code.
- Keep all settings (paths, chunk size, overlap, top-k, model names, and collection name) in `src/rag/config.py`. Do not add magic numbers elsewhere.
- If Ollama is unavailable, show one relevant source sentence as a clearly labeled extractive fallback; keep friendly failures for an empty vector store or empty question. Never show a raw traceback in the UI.
- Never invent evaluation numbers, test answers, or facts. Report only results obtained by actually running the evaluation.

## Project layout

```text
AGENTS.md
.github/copilot-instructions.md
README.md
requirements.txt
.gitignore
data/raw/
chroma_db/                 # generated local index; do not commit
src/rag/
scripts/
app/
eval/
eval/results/              # generated evaluation output
tests/
report/
docs/
```

## Commands

Run these commands from the project root after activating the virtual environment and installing `requirements.txt`:

```text
python scripts/download_wikipedia.py
python scripts/ingest.py --reset
streamlit run app/streamlit_app.py
python scripts/evaluate.py
pytest
```

Ollama is optional for chat questions because the app has an extractive fallback. The local service and configured model are required for full answer generation and evaluation.

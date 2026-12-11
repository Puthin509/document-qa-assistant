# Document Q&A Assistant using RAG

This project is a small, local Retrieval-Augmented Generation assistant for questions about Indian space exploration. It loads Wikipedia extracts and other local PDF, Markdown, or text files, splits them into overlapping chunks, embeds them with `all-MiniLM-L6-v2`, and searches a persistent ChromaDB collection. A local Ollama model answers from the retrieved evidence when available; otherwise, the chat selects one relevant source sentence as an extractive fallback. The Streamlit chat shows which files supported each answer. No paid APIs or cloud inference are used.

For a detailed architecture and contributor guide intended for Claude Code, see [CLAUDE.md](./CLAUDE.md).

## Architecture

```mermaid
flowchart LR
    D[Documents] --> L[Loader] --> C[Chunker] --> E[Embedder] --> V[(ChromaDB)]
    Q[Question] --> QE[Embedder] --> R[Retriever] --> P[Grounded prompt] --> O[Ollama LLM]
    V --> R
    O --> A[Answer + sources]
    R --> A
```

## Prerequisites

- Python 3.10 or later (3.12 is supported by the pinned packages).
- Ollama is optional for the chat app. Install it from [ollama.com](https://ollama.com/) and download the default model with `ollama pull llama3.2:3b` for generated answers.
- Allow enough disk space for the Python packages and embedding model. Ollama and its model need additional space. A GPU is not required.

## Setup and run

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_wikipedia.py
python scripts/ingest.py --reset
streamlit run app/streamlit_app.py
```

For generated answers, install Ollama and run `ollama pull llama3.2:3b` before starting the app. Answers are concise, single-sentence summaries grounded in the retrieved documents. If Ollama is unavailable, the app selects one relevant sentence from the retrieved evidence as an extractive fallback.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_wikipedia.py
python scripts/ingest.py --reset
streamlit run app/streamlit_app.py
```

If Ollama is installed but is not running as a background service, start it in another terminal with `ollama serve`. The app uses `llama3.2:3b` by default; change `OLLAMA_MODEL` in `src/rag/config.py` and pull that model to use another supported local model. The full evaluation command requires Ollama; `--retrieval-only` does not.

### Other commands

```text
python scripts/download_wikipedia.py
python scripts/ingest.py --reset
python scripts/ingest.py --chunk-size 500 --chunk-overlap 100
python scripts/evaluate.py --top-k 4
python scripts/evaluate.py --retrieval-only --top-k 4
pytest
```

The download script keeps existing files if the network is unavailable. Re-ingestion upserts by deterministic chunk ID; `--reset` rebuilds the collection from scratch.
Use `--retrieval-only` to compare source ranking without Ollama; generated-answer metrics are left unavailable rather than reported as zero.

## Folder structure

```text
.
├── AGENTS.md
├── CLAUDE.md
├── .github/copilot-instructions.md
├── app/streamlit_app.py
├── data/raw/                 # input .txt, .md, and .pdf files
├── docs/viva_notes.md
├── eval/
│   ├── test_questions.json
│   └── results/              # generated CSV and summary
├── report/report.md
├── scripts/                  # download, ingest, evaluation
├── src/rag/                  # readable pipeline modules
└── tests/
```

## Design choices

- **Chunking:** the recursive splitter uses paragraphs and sentences before words, with an 800-character default and 150-character overlap. The overlap reduces the chance that a useful fact falls across a chunk boundary. Both values can be overridden during ingestion for experiments.
- **Embeddings:** `all-MiniLM-L6-v2` is a compact open sentence-transformer that can run locally on CPU. The title is prepended for embedding, while the original chunk text is retained for answers and source display. Vectors are normalized before cosine search.
- **Vector store:** ChromaDB stores vectors and source metadata persistently in the local `chroma_db/` folder. This folder is generated and git-ignored.
- **Answer model:** Ollama serves the configurable `llama3.2:3b` model locally. The prompt requests one concise, evidence-grounded sentence. If Ollama is unavailable, the app selects a relevant source sentence as an extractive fallback. Full evaluation disables the fallback so it never reports fallback text as generated answers.
- **Evaluation:** `python scripts/evaluate.py --top-k N` writes per-question results and a metrics summary to `eval/results/`. Its hit rate and MRR check source retrieval, keyword score checks expected terms, refusal accuracy covers unanswerable items, and latency measures retrieval plus generation. The CSV has a blank `manual_grade` column for later review.

## Evaluation results

The committed evaluation is a retrieval-only run because Ollama was unavailable when those measurements were recorded. Generated-answer metrics were not measured in that run. Use the normal command after starting Ollama to measure them with the current project; see [eval/results/summary.md](eval/results/summary.md) and [eval/results/results.csv](eval/results/results.csv) for the recorded retrievals.

| Metric | Measured result |
|---|---:|
| Retrieval hit rate @ 4 (10 answerable questions) | 1.000 |
| MRR (10 answerable questions) | 0.950 |
| Average retrieval latency @ 4 | 0.456 seconds |
| Mean keyword score | Not measured (Ollama unavailable) |
| Refusal accuracy (2 unanswerable questions) | Not measured (Ollama unavailable) |
| Average end-to-end latency | Not measured (Ollama unavailable) |

These are measurements on this small, hand-checked set, not a general quality guarantee. Retrieval latency includes a cold query and may vary between runs.

## Limitations

The assistant can only answer from the documents that have been downloaded and indexed. Extracted Wikipedia text may omit details or formatting, and basic PDF text extraction does not reliably recover tables, diagrams, or scanned pages. Retrieval is semantic only, the evaluation set is small, answers depend on local model quality, and each question is independent (no conversational memory). The refusal behavior is guided by a prompt rather than guaranteed by a separate verification step.

## What I learned

The project makes each RAG step visible: document parsing, character-based chunking, normalized embeddings, cosine retrieval, evidence formatting, and local generation. Separating the modules makes it easier to test retrieval without a running LLM and to compare chunk and top-k settings without changing the user interface.

## Future scope

Useful next steps include hybrid BM25 and vector search, reranking, improved PDF/table parsing, conversation memory, uploading documents in the UI, and a larger independently checked evaluation set.

## Dataset attribution

The downloaded article text is from Wikipedia and is available under the Creative Commons Attribution-ShareAlike (CC BY-SA) license. Article contributors retain their respective attribution. Source articles: [ISRO](https://en.wikipedia.org/wiki/Indian_Space_Research_Organisation), [Chandrayaan-1](https://en.wikipedia.org/wiki/Chandrayaan-1), [Chandrayaan-2](https://en.wikipedia.org/wiki/Chandrayaan-2), [Chandrayaan-3](https://en.wikipedia.org/wiki/Chandrayaan-3), [Mars Orbiter Mission](https://en.wikipedia.org/wiki/Mars_Orbiter_Mission), [Aditya-L1](https://en.wikipedia.org/wiki/Aditya-L1), [Gaganyaan](https://en.wikipedia.org/wiki/Gaganyaan), [Polar Satellite Launch Vehicle](https://en.wikipedia.org/wiki/Polar_Satellite_Launch_Vehicle), [Geosynchronous Satellite Launch Vehicle](https://en.wikipedia.org/wiki/Geosynchronous_Satellite_Launch_Vehicle), and [Vikram Sarabhai](https://en.wikipedia.org/wiki/Vikram_Sarabhai).

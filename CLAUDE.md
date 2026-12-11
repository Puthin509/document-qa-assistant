# Claude Code Project Guide

This file is persistent project context for Claude Code. Read it together with
`AGENTS.md`, `.github/copilot-instructions.md`, and `README.md` before making
changes.

## Project purpose

This is a local Retrieval-Augmented Generation (RAG) assistant for questions
about Indian space exploration. It loads a small set of source documents, splits
them into searchable chunks, indexes the chunks in a local ChromaDB collection,
retrieves evidence for a question, and asks a local Ollama model to answer from
that evidence. The Streamlit UI displays the answer separately from its source
excerpts.

The application is designed to be understandable as a sequence of small Python
modules rather than a large orchestration framework. It does not use a hosted
LLM API. The Wikipedia download step needs internet access; document processing,
vector search, and Ollama inference are local.

## RAG flow

```text
Wikipedia extracts or local files
        |
        v
scripts/download_wikipedia.py (optional)
        |
        v
data/raw/
        |
        v
loader.load_documents()
        |
        v
chunker.chunk_documents()
        |
        v
embedder.embed_chunks()
        |
        v
vector_store.add_chunks() ------> local chroma_db/

User question
        |
        v
embedder.embed_texts()
        |
        v
retriever.retrieve()
        |
        v
prompts.build_prompt()
        |
        v
llm.generate() / llm.generate_stream()
        |
        v
pipeline.ask() ------> Streamlit answer card + expandable sources
```

### Ingestion

1. `scripts/download_wikipedia.py` optionally fetches plain-text extracts for
   ten configured ISRO and Indian space-exploration articles from the MediaWiki
   API. It cleans trailing navigation/reference sections and writes UTF-8 text
   files under `data/raw/`. Existing files remain available if a request fails.
2. `src/rag/loader.py` reads `.txt`, `.md`, and `.pdf` files in stable filename
   order. Text and Markdown files become one record per file. PDFs become one
   record per non-empty page, preserving the page number. Empty and unreadable
   inputs are logged and skipped.
3. `src/rag/chunker.py` splits each record using paragraph, line, sentence,
   word, and character boundaries, in that order. Each chunk retains its source,
   title, page, and a stable source-local index. Chunks shorter than the
   configured minimum are omitted.
4. `src/rag/embedder.py` prepends the document title to chunk text for
   embedding, then encodes it with the configured sentence-transformer. The
   vectors are normalized. Original chunk text, not the title-prefixed text, is
   stored and shown to users.
5. `src/rag/vector_store.py` upserts each chunk and embedding into a persistent
   ChromaDB collection using cosine distance. Stable chunk IDs make repeated
   ingestion idempotent. `--reset` deletes and rebuilds the configured
   collection.

### Question answering

1. `pipeline.ask()` trims the question, rejects an empty question, and checks
   that the vector store is not empty.
2. `retriever.retrieve()` embeds the question, asks ChromaDB for the nearest
   chunks, converts cosine distance to a bounded similarity score with
   `1 - distance`, applies the configured score filter, and sorts by score.
3. `prompts.build_prompt()` provides the evidence and asks for exactly one
   concise sentence, grounded only in the evidence. It instructs the model to
   refuse with the fixed sentence
   `I could not find this in the provided documents.` when the evidence does not
   answer the question. Source filenames and excerpts are displayed separately
   by the UI rather than included in the answer.
4. `llm.generate()` calls the local Ollama chat API with the configured model,
   temperature, and context size. The pipeline also exposes a streaming path,
   although the current Streamlit UI requests a complete answer so it can apply
   its answer fallback before displaying the result.
5. The UI shows the answer in a bordered card. An expandable `Sources` section
   contains the filename, optional PDF page, similarity score, and a short
   excerpt for each retrieved chunk.

## Local answer fallback

Ollama is optional for interactive chat. If the service or configured model is
unavailable, the pipeline selects a sentence from the retrieved evidence and
labels it as an extractive fallback; it does not pretend that the sentence was
generated or summarized by a language model.

In the current non-streaming chat path, the same sentence selection is used
when the model returns the exact refusal sentence even though a retrieved
sentence has enough query-term overlap to support an answer. The selection:

- strips simple section-heading lines and splits retrieved text into sentences;
- compares normalized question words with each sentence;
- gives temporal query terms such as “after” and “before” priority when present;
- requires at least `FALLBACK_MIN_QUERY_TERM_MATCHES` matching non-stop words.

If there is not enough matching evidence, the fixed refusal or a friendly
unavailable message is preserved. The fallback is intentionally small and
extractive. It is not a second language model and may not synthesize facts
across multiple sentences.

`pipeline.ask(..., allow_fallback=False)` disables both forms of fallback. The
full evaluator uses this mode so fallback text is never scored as a generated
answer. The streaming pipeline only falls back when Ollama fails before
yielding its first token; it does not replace an answer after partial output has
already been shown.

## Repository map

| Path | Responsibility |
|---|---|
| `app/streamlit_app.py` | Chat UI, local index status, answer card, source excerpts, top-k control, and clear-chat action. |
| `src/rag/config.py` | Central paths, chunking/retrieval settings, model names, collection, fallback threshold, and download settings. |
| `src/rag/loader.py` | Reads supported local text, Markdown, and PDF inputs. |
| `src/rag/chunker.py` | Makes overlapping chunks with source metadata and deterministic IDs. |
| `src/rag/embedder.py` | Loads and caches Sentence Transformers; returns normalized embeddings. |
| `src/rag/vector_store.py` | Owns the persistent Chroma client/collection and batch upsert/query operations. |
| `src/rag/retriever.py` | Embeds questions and turns Chroma distances into ranked evidence records. |
| `src/rag/prompts.py` | Defines the refusal text and grounded one-sentence prompt. |
| `src/rag/llm.py` | Wraps local Ollama calls and translates service/model availability errors. |
| `src/rag/pipeline.py` | Validates questions, connects retrieval to generation, and handles extractive fallback. |
| `scripts/download_wikipedia.py` | Downloads and cleans the configured article extracts. |
| `scripts/ingest.py` | Command-line ingestion, including reset and chunk-size/overlap options. |
| `scripts/evaluate.py` | Runs either full answer evaluation or retrieval-only evaluation and writes CSV/Markdown results. |
| `data/raw/` | Versioned source documents used by ingestion. |
| `chroma_db/` | Generated local vector index; ignored by Git and rebuilt with ingestion. |
| `eval/test_questions.json` | Hand-checked evaluation questions, expected sources, and expected answer terms. |
| `eval/results/` | Evaluation outputs. The committed files represent the recorded run, not necessarily a run of the current code. |
| `tests/` | Focused tests for chunking, prompts, retrieval, and pipeline behavior. |
| `docs/viva_notes.md` | Short explanations and likely project presentation questions. |
| `report/report.md` | Detailed project report, experiments, results, and limitations. |
| `README.md` | User-facing setup, commands, architecture overview, and dataset attribution. |

## Important records and identifiers

The loader emits dictionaries with `text`, `source`, `page`, and `title`.
`page` is `None` for text/Markdown and a one-based integer for PDFs.

The chunker adds `chunk_index` and `chunk_id`. IDs use the form
`<source>::<index>`, so rerunning ingestion upserts existing chunks instead of
duplicating them. Chroma stores the original chunk text and metadata including
source, title, page, and chunk index; a missing PDF page is stored as `-1`.

The retriever returns dictionaries containing:

- `text`: original chunk text;
- `source`: filename;
- `page`: one-based PDF page or `None`;
- `chunk_index`: source-local chunk index;
- `score`: bounded cosine similarity used for ordering.

Similarity is a ranking signal, not a calibrated probability that an answer is
correct. Chroma always returns nearest neighbors when the collection is
non-empty; for unrelated questions, retrieved passages can still be irrelevant.

## Central configuration

Keep changes to project-wide settings in `src/rag/config.py`. Key defaults are:

| Setting | Default | Meaning |
|---|---:|---|
| `CHUNK_SIZE` | 800 characters | Maximum chunk size used by default ingestion. |
| `CHUNK_OVERLAP` | 150 characters | Repeated context between adjacent chunks. |
| `MIN_CHUNK_LENGTH` | 50 characters | Shorter chunks are skipped. |
| `TOP_K` | 4 | Number of chunks retrieved by default. |
| `MIN_SCORE` | 0.0 | Minimum similarity score retained. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformer model. |
| `OLLAMA_MODEL` | `llama3.2:3b` | Local answer model. |
| `OLLAMA_TEMPERATURE` | 0.1 | Generation temperature. |
| `OLLAMA_NUM_CTX` | 4096 | Ollama context option. |
| `COLLECTION_NAME` | `isro_documents` | Chroma collection name. |
| `FALLBACK_MIN_QUERY_TERM_MATCHES` | 2 | Minimum lexical overlap for selecting an extractive answer. |
| `SOURCE_SNIPPET_LENGTH` | 300 characters | Maximum excerpt length displayed in the UI. |

Paths are derived from the repository root in the same file. Do not scatter
these settings as unrelated magic numbers across modules.

## Setup and common commands

Run commands from the repository root. The following Windows PowerShell setup
uses the local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_wikipedia.py
python scripts/ingest.py --reset
streamlit run app/streamlit_app.py
```

The raw dataset is versioned, so downloading is optional when those files are
already present. Re-ingest after changing source files or chunk settings.

Ollama is only needed for generated answers and full answer evaluation:

```powershell
ollama pull llama3.2:3b
ollama serve
```

Ollama may already run as a background service on Windows. Do not start a second
`ollama serve` if the local service is already listening. Without Ollama, chat
uses the extractive sentence fallback.

Useful project commands:

```text
python scripts/ingest.py --reset
python scripts/ingest.py --chunk-size 500 --chunk-overlap 100
python scripts/evaluate.py --top-k 4
python scripts/evaluate.py --retrieval-only --top-k 4
pytest
```

`--retrieval-only` needs the local vector index but does not call Ollama. Full
evaluation requires the configured Ollama model and intentionally disables
answer fallback.

## Evaluation

The evaluation set contains twelve questions: ten answerable questions with
expected source files and two unanswerable questions. `evaluate.py` reports:

- retrieval hit rate: whether the expected source occurs in top-k;
- MRR: reciprocal rank of the first matching source;
- keyword score: fraction of expected terms found in the generated answer;
- refusal accuracy: correct fixed refusals on unanswerable questions;
- latency: retrieval plus generation for full evaluation, retrieval-only time
  for retrieval-only evaluation.

Do not treat the small hand-checked set as a broad quality guarantee. Never
invent or estimate results. Evaluation writes `eval/results/results.csv` and
`eval/results/summary.md`; inspect the diff before committing updated results.

## Error behavior and limitations

- Empty questions are rejected with a friendly message.
- An empty vector collection asks the user to run ingestion.
- Ollama connection/model errors are translated to a readable local setup hint;
  the chat uses its extractive fallback where possible.
- The UI catches expected user-facing errors and does not display raw
  tracebacks.
- RAG answers are only as good as the available corpus and retrieved chunks.
  The prompt guides the model but cannot guarantee correctness.
- Search is vector-only: there is no BM25 hybrid search or reranker.
- Questions are independent; previous chat messages are displayed but are not
  passed to the model as conversation context.
- Text extraction may lose PDF tables, scanned pages, and document formatting.
- Wikipedia extracts are governed by CC BY-SA. Keep the source attribution in
  `README.md` when modifying the dataset.
- This public repository currently has no `LICENSE` file; do not assume a
  particular license for the project code.

## Guidance for future changes

- Keep modules small, functions direct, names descriptive, and types useful.
- Prefer existing helpers and patterns; avoid unnecessary classes or
  dependencies.
- Keep user-visible failures explicit and friendly. Do not hide unexpected
  errors with broad catches or successful-looking defaults.
- Add focused tests for new behavior in the existing test files.
- Run the smallest relevant test set while iterating, then the full `pytest`
  suite before a release or broad change.
- Do not commit `.venv/`, `chroma_db/`, `.pytest_cache/`, `.env`, or Python
  bytecode; these are covered by `.gitignore`.

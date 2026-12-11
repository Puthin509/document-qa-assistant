# Document Q&A Assistant using RAG

## Problem statement

Companies keep policies, manuals, and frequently asked questions in documents that are difficult to search. This capstone implements a small question-answering assistant that retrieves relevant passages before asking a language model to respond. The answer is meant to stay within the supplied evidence, and the interface exposes source filenames so a user can verify what it used. The demonstration corpus covers Indian space exploration and was downloaded from Wikipedia. All processing and inference are local after the required models and packages have been installed.

The project is intentionally modular. It does not use a full orchestration framework: each stage is a short Python module that can be inspected and tested. This makes the data path easier to explain in a viva and allows the retriever to be checked without an LLM.

## Dataset

The downloader uses the MediaWiki API to retrieve plain-text extracts for ten articles: ISRO, Chandrayaan-1, Chandrayaan-2, Chandrayaan-3, Mars Orbiter Mission, Aditya-L1, Gaganyaan, Polar Satellite Launch Vehicle, Geosynchronous Satellite Launch Vehicle, and Vikram Sarabhai. The resulting UTF-8 files have the article title first, and trailing references and navigation sections are removed. Each document is loaded with its filename as provenance; the loader also supports Markdown and PDFs, retaining PDF page numbers.

The evaluation set contains twelve questions based on the downloaded files: ten answerable factual or explanatory questions with exact supporting evidence, and two unrelated, unanswerable questions. It is a small verification set, not a statistically representative benchmark. Wikipedia is licensed under CC BY-SA; links to each source article appear in the README.

## Pipeline architecture

For ingestion, the loader reads the source files, the recursive character splitter produces passages, the sentence-transformer converts title-plus-passage text into normalized vectors, and ChromaDB persists those vectors with the plain text and metadata. At question time, the question is embedded using the same model. ChromaDB ranks passages by cosine distance; the retriever converts the distances to similarity scores and returns the best passages with their source names. The prompt presents the retrieved evidence and instructs the model to answer only from it in one concise sentence or use the fixed refusal sentence. Sources are displayed separately from the answer. Ollama runs the configured model locally when available. If it is unavailable in the chat app, Streamlit selects one relevant source sentence as an extractive fallback.

Stable source-and-index chunk IDs let ingestion upsert rather than duplicate records on a repeat run. The default local Chroma collection contained 555 chunks after the final 800-character ingestion. Their measured mean text length was 535.9 characters; the ingestion command reported 31.4 seconds on this machine. CPU was used for embedding.

## Chunking experiment

`RecursiveCharacterTextSplitter` tries paragraph and line boundaries before sentence, word, and character boundaries. The default is 800 characters with 150 characters of overlap. The overlap repeats context at boundaries so a fact is less likely to become two incomplete fragments. The comparison below re-ingested the same ten files at each setting, then ran the evaluator's retrieval-only mode at top-k 4. Alternative overlap was set to 100 for size 500 and 200 for size 1200.

| Chunk size | Overlap | Indexed chunks | Mean chunk characters | Retrieval hit @ 4 | MRR |
|---:|---:|---:|---:|---:|---:|
| 500 | 100 | 878 | 336.1 | 1.000 | 1.000 |
| 800 | 150 | 555 | 535.9 | 1.000 | 0.950 |
| 1200 | 200 | 370 | 802.6 | 1.000 | 0.950 |

These are observed retrieval metrics on the ten answerable questions only; they do not establish that one setting is universally better. The 1200-character setting used fewer, longer chunks but put one expected source second for a question combining Chandrayaan-3's launch and landing dates. The 800-character setting also had one rank-two result: the water-achievement question ranked a Chandrayaan-2 chunk before the Chandrayaan-1 source. In the 500-character run, all ten expected sources ranked first. The default was restored after the experiment.

## Model choices

`all-MiniLM-L6-v2` was selected as a compact sentence-transformer that can embed locally on CPU. Normalized vectors make cosine similarity straightforward. The title is prepended only for embedding so a passage inherits the topic of its source; the unmodified passage is stored for display and prompt context. ChromaDB provides a persistent local collection with cosine distance and avoids a hosted vector service.

The configured generator is Ollama with `llama3.2:3b`, with the model name in one settings file so it can be changed to another locally installed model such as `mistral:7b`. The small model is intended to keep inference practical on a normal laptop. A low temperature and context-only prompt make the demonstration more predictable, but neither proves factual correctness. No paid API or cloud inference is used.

## Evaluation results

The current environment did not have the Ollama executable or a local Ollama service. The full command `python scripts/evaluate.py --top-k 4` was therefore unable to generate answers. I did not fill in expected-answer matches, keyword scores, refusal accuracy, or end-to-end latency without generated responses. To still measure the retrieval stage and complete the chunk-size and top-k comparisons, `evaluate.py` provides `--retrieval-only`, which records retrieval metrics and explicitly marks generation-dependent results unavailable.

On the clean default 800/150 index, the measured retrieval hit rate was 1.000 for top-k 2, 4, and 6, while MRR was 0.950 at all three settings. One correct source was ranked second, and including more chunks did not change that rank. The corresponding per-run average retrieval latencies were 0.448, 0.434, and 0.434 seconds; these small differences are sensitive to cold-start work and are not a reliable speed comparison. A later top-k 4 run measured 0.456 seconds. The CSV and summary file currently contain the retrieval-only top-k 4 run; generated-answer fields are blank by design.

| Metric | Result |
|---|---:|
| Retrieval hit rate @ 4 | 1.000 |
| MRR @ 4 | 0.950 |
| Mean keyword score | Not measured: Ollama unavailable |
| Refusal accuracy | Not measured: Ollama unavailable |
| Average end-to-end latency | Not measured: Ollama unavailable |

## Error analysis and limitations

The retrieval-only rows expose useful failure modes without pretending to evaluate generated text. First, at 800 characters the water-achievement question ranked a Chandrayaan-2 passage before the correct Chandrayaan-1 source; at 1200 characters, the combined launch-and-landing question ranked Chandrayaan-2 before Chandrayaan-3. These near-matches show that related mission names and broad question wording can introduce ambiguity even when the expected source remains in top-k. Second, the two unanswerable questions still retrieved unrelated chunks, as expected from a nearest-neighbor search that always returns its top-k results. A future confidence threshold or a learned refusal check could help, but refusal accuracy remains unmeasured until Ollama is available.

There are also ingestion limitations. Plain-text extracts can lose article formatting, and basic PDF extraction cannot reliably recover tables, diagrams, or scanned pages. Semantic retrieval may miss exact terms or return adjacent but irrelevant material. The small evaluation set has only two unanswerable examples and does not test robustness across many phrasings. Prompting can reduce hallucinations but cannot guarantee that the model follows the instruction. Local CPU generation latency and answer quality remain unknown in this environment.

## Conclusion

The project demonstrates the complete local RAG structure through ingestion, semantic retrieval, source metadata, a grounded prompt, a streaming chat interface, and focused tests. The default index and retrieval-only evaluation are reproducible, and the measured chunk-size comparison shows the trade-off between index size and ranking. To finish the generation-dependent part, install and start Ollama, run `ollama pull llama3.2:3b`, then run `python scripts/evaluate.py --top-k 4` and the desired top-k comparisons. Only those resulting answers can support keyword, refusal, and end-to-end latency conclusions.

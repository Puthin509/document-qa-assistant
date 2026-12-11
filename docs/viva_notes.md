# Viva notes

## Pipeline stages

| Stage | What it does and why | Key setting and effect |
|---|---|---|
| Download / loading | The downloader fetches plain-text article extracts; the loader reads UTF-8 text, Markdown, and PDF pages and retains filenames and page numbers. | Supported extensions are `.txt`, `.md`, and `.pdf`; empty pages and files are skipped. |
| Chunking | The recursive character splitter breaks long documents into retrieval-sized passages while preserving useful boundaries. | Default size is 800 characters and overlap is 150. Larger chunks provide more context but may dilute a fact; overlap reduces boundary misses but increases index size. |
| Embedding | Sentence-transformers maps each title-plus-chunk or question to a vector so semantically similar text can be compared. | `all-MiniLM-L6-v2` is compact and works on CPU. Normalization makes cosine similarity easy to compare. |
| Vector storage | ChromaDB persists chunk text, embeddings, and source metadata locally. | The collection uses cosine distance. Re-ingestion upserts stable IDs instead of duplicating records. |
| Retrieval | The question vector searches for its nearest chunks; the source metadata is retained for citations. | `top_k` controls how many passages reach the prompt. Higher values can add evidence but also add noise and consume context. |
| Prompting | The prompt separates instructions from numbered evidence blocks and requires a fixed refusal when evidence is absent. | Strict context-only wording reduces unsupported answers, but a language model may still fail to follow instructions. |
| Generation | Ollama runs the configured model locally and streams a concise, one-sentence answer. If it is unavailable, the app selects one relevant source sentence as an extractive fallback. | `llama3.2:3b` and temperature `0.1` favor a small, consistent local demo. Larger models need more memory and can be slower. |
| Evaluation | The script compares retrieved sources and generated text against hand-checked questions. Full evaluation requires Ollama and does not use the chat fallback. | Top-k is adjustable. The set is small, so scores are diagnostic rather than a broad quality guarantee. |

## Likely viva questions

1. **What is an embedding?**  
   A numeric vector representing the meaning of a piece of text. Similar meanings should have nearby vectors.

2. **Why use a RAG system instead of only an LLM?**  
   Retrieval supplies relevant project documents to the model, so answers can be grounded in a changeable corpus and linked to sources.

3. **Why split documents into chunks?**  
   Embedding a whole manual can hide local facts and exceed model input limits. Chunks let retrieval select focused passages.

4. **Why use overlap?**  
   A sentence or fact can cross a chunk boundary. Repeating a small region in the next chunk helps keep that fact retrievable as one passage.

5. **Why is the chunk size 800 characters?**  
   It is a readable, configurable starting point that keeps passages relatively focused for the compact embedding model. It should be checked against measured retrieval results.

6. **What is top-k?**  
   The number of nearest chunks returned for a question. Too small can miss evidence; too large can add irrelevant context.

7. **What is cosine similarity?**  
   A measure of the angle between vectors. It emphasizes direction and is useful for semantic embeddings.

8. **How does cosine distance differ from Euclidean distance?**  
   Cosine distance compares vector directions; Euclidean distance compares straight-line separation and is more affected by vector magnitude.

9. **Why normalize vectors?**  
   Normalized vectors have unit length, so their dot product equals cosine similarity and magnitude does not dominate the comparison.

10. **Why prepend the title before embedding?**  
    It gives an otherwise short passage its document topic, helping distinguish similar phrases from different subjects. The displayed source text remains unchanged.

11. **What causes hallucination, and how does the prompt help?**  
    A model can produce plausible text beyond the evidence. The system prompt limits answers to retrieved passages and specifies a refusal sentence, but prompting cannot guarantee correctness.

12. **Why run a small quantized local model?**  
    A small quantized model lowers memory and compute requirements. The trade-off is that it may reason or follow instructions less reliably than a larger model.

13. **What does the vector database store?**  
    It stores the chunk text, its embedding, and metadata such as filename, page, and chunk index so retrieval can return evidence and provenance.

14. **What is the difference between retrieval hit rate and MRR?**  
    Hit rate asks whether the expected source appears anywhere in top-k. MRR also rewards placing the first correct source near the top.

15. **What are RAG's limitations?**  
    Retrieval can miss evidence, source parsing can lose structure, context can be noisy, and the generator can still misread or invent details. Quality depends on corpus and evaluation coverage.

# Phase 00: repository audit

Source: main snapshot 929ab4b97db475c80b94c76533e8a1354055a7a3.
The actual repository uses Streamlit, Groq (text and vision), SentenceTransformer MiniLM,
ChromaDB cosine HNSW, LangChain documents, recursive chunking and TF-IDF/RRF.
The attached plan assumed Gemini and FAISS; retaining the actual provider and Chroma
is deliberate. Optional FAISS should not replace the existing persistence by default.

Existing flow: upload -> format-aware multimodal loaders -> chunk -> MiniLM ->
Chroma HNSW + sequential TF-IDF -> weighted RRF -> top K -> source-labeled prompt ->
Groq -> Markdown/LaTeX and citations. Existing evaluation includes source hit/MRR,
embedding similarity and optional LLM judge.

Gaps: full reset on ingest, sequential dense/lexical, fixed RRF and top K, no
stage timings, no cache, no reranker, no stream, no citation validation, no identity
provider beyond isolated Streamlit session, no load tests or benchmark corpus.
Keep existing multimodal extraction and formatting. Do not expose confidential data.

Reproducible retrieval benchmark uses 12 labeled synthetic questions and 4 synthetic
documents. Fixture embeddings are deterministic hash vectors, NOT MiniLM.
Live end-to-end generation, faithfulness, TTFT and cost require Groq credentials;
do not treat retrieval timing as full response timing.
Run: python benchmarks/run.py --project /path/to/baseline --out reports/baseline --lexical tfidf --sequential

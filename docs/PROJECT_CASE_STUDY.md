# Project case study (verified scope)

Problem: enterprise document QA needs accurate evidence, responsive user experience
and repeatable performance measurements. The original system was a multimodal
Streamlit RAG app with Groq, Chroma HNSW, MiniLM and TF-IDF/RRF.

Upgrades: stage traces, optional vector backends, BM25 and configurable concurrency,
session caching, adaptive context and bounded multi-query retrieval, incremental
document snapshots, streaming with label validation, session analytics and regression tests.
Retained original loaders, rendering and Groq model fallback.

Evidence: see FINAL_RELEASE_REPORT and reports/*.json. Fixture tests are not
production use, live LLM accuracy or business impact. The benchmark does not
measure user productivity, live latency, faithfulness or cloud cost.

Interview: explain measuring the critical path before tuning, exact-vs-ANN
accuracy/latency trade-off, hybrid search for exact identifiers, preserving citations,
the difference between streaming TTFT and completed latency, and access-aware
cache invalidation. Explain why a fast local retrieval metric cannot be presented
as a full model response time.

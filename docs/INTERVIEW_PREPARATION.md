# Interview preparation

1. How did you diagnose RAG latency? Stage spans and baseline fixture benchmark;
   measure embedding, retrieval, fusion, context assembly, generation and TTFT
   separately (overlapping operations are not summed).
2. Why retain Chroma? Existing application already used cosine HNSW. Optional
   FAISS exact and HNSW are comparative backends; tiny-corpus exact search can win.
3. Why hybrid search? Dense semantic similarity handles meaning, BM25 handles
   terms/identifiers; RRF merges ranks without mixing incompatible raw scores.
4. What did the measurement reveal? Compare actual report rows; repeated cache
   hits reduce median retrieval latency, but cold/tail latency is not uniformly improved.
5. What is adaptive RAG? Lightweight categories choose depth and optional model;
   bounded multi-query retrieval is enabled only for complex questions.
6. How is cache correctness managed? Session scope, index version, configuration,
   TTL, invalidation on document changes, conservative response-cache eligibility.
7. What is streaming? Incremental content improves perceived latency; final
   citation validation can reject provisional output. It does not guarantee shorter total time.
8. How do you evaluate quality? Source recall, MRR, nDCG; for real answers validate
   correctness, faithfulness and claims with labeled human review.
9. What are limitations? No live Groq run or MiniLM measurement in this environment;
   no SSO, malware scanning or enterprise deployment guarantees.

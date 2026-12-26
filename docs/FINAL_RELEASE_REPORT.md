# Draft release report — upgrade phases 00–13

**Recommendation: draft review / not production ready.** Local regression tests
and fixture benchmark run, but genuine generation, MiniLM and enterprise security
validation were not possible in this executor.

## Measured local results (retrieval and prompt preparation only)

12 synthetic questions, 3 repetitions each; 4 document sources; deterministic hash
fixture embeddings, real Chroma/FAISS indexes. No Groq generation. P95 descriptive,
not a production SLA.

| Configuration | P50 ms | P95 ms | Recall | MRR | Errors |
|---|---:|---:|---:|---:|---:|
| baseline | 4.009 | 8.711 | 0.80 | 0.80 | 0 |
| faiss_exact | 1.050 | 2.712 | 0.90 | 0.90 | 0 |
| faiss_hnsw | 1.534 | 2.952 | 0.90 | 0.90 | 0 |
| optimized_cached | 0.273 | 12.861 | 0.90 | 0.90 | 0 |
| optimized_chroma | 4.623 | 8.306 | 0.90 | 0.90 | 0 |
| parallel_tfidf | 7.351 | 19.055 | 0.80 | 0.80 | 0 |
| sequential_bm25 | 2.114 | 3.249 | 0.90 | 0.90 | 0 |

Baseline was measured from the unchanged source snapshot. Cached optimized median
is 93.2% lower for this repeated fixture workload;
P95 is not uniformly improved. Do not claim this as end-to-end RAG latency.
Sequential BM25 and exact FAISS are faster in this small fixture than parallel
Chroma/HNSW. Chroma remains the default for compatibility; sequential is the
conservative default, with parallel and FAISS selectable. Source recall improved
from 80% to 90% on the fixture, not a production corpus.
Actual correctness, faithfulness, live TTFT, price and business impact are unmeasured.

## Validation
- 22 local tests passed, including 11 original regression cases and new tests.
- 90 local retrieval-only load requests at 1/5/10 concurrency: no failures; see load.json.
- Streamlit AppTest startup without external key or model download passed.
- FAISS exact/HNSW build, query, filter and persistence tested.
- Provider streaming tested with a deterministic fake; real provider not exercised.
- Full dependency install attempted, but GPU/Torch download exceeded execution
  resources. Required non-model dependencies installed. MiniLM weights unavailable.
- No Groq API key configured. Docker image not built.

## Phase matrix
See FEATURE_COMPLETENESS_MATRIX.csv. Phase 0–13 work is represented in this
branch; not all requirements are complete. No phases are certified production-ready.

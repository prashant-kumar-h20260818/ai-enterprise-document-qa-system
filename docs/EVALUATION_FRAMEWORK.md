# Reproducible evaluation

Use a clean baseline checkout at commit 929ab4b97db475c80b94c76533e8a1354055a7a3.
From the upgraded checkout:

```bash
python benchmarks/run.py --project /path/to/baseline --out reports/baseline --lexical tfidf --sequential
python benchmarks/run.py --out reports/optimized_chroma --no-cache
python benchmarks/run.py --out reports/optimized_cached
python benchmarks/run.py --out reports/sequential_bm25 --no-cache --sequential
python benchmarks/run.py --out reports/parallel_tfidf --no-cache --lexical tfidf
python benchmarks/run.py --out reports/faiss_exact --no-cache --backend exact
python benchmarks/run.py --out reports/faiss_hnsw --no-cache --backend hnsw
python benchmarks/load.py --users 1 5 10 --requests 30
```

Four synthetic policy files and 12 handcrafted questions (3 repetitions each).
The default fixture hash embedding isolates local retrieval mechanics; use
--real-embeddings to run actual MiniLM when its model/dependencies are installed.
Scores are source-level, not passage-level. Precision in the fixture report is
precision over returned unique sources. Unanswerable queries are separate;
RR, recall, precision and nDCG are undefined when labels are absent.
First pass is not a process cold start and includes one deliberately repeated question.
P95 is descriptive for 36 queries, not a reliable production tail estimate.
Benchmark outputs contain no private documents; timings vary by machine/load.
The existing Streamlit evaluation supports actual Groq generation and optional
judge with a curated uploaded gold dataset when credentials are configured.
Human review and a held-out real corpus are needed before quality claims.

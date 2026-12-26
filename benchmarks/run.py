"""Reproducible local retrieval benchmark. Hash embeddings are a fixture, not MiniLM."""
import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

class FixtureEmbedding:
    model_name = "fixture-hash-v1"
    dimension = 512
    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                j = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "little") % self.dimension
                out[i, j] += 1
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out

def metrics(actual, expected):
    actual = list(dict.fromkeys(actual))
    expected = set(expected)
    flags = [int(a in expected) for a in actual]
    if not expected:
        return {"recall": None, "precision": None, "mrr": None, "ndcg": None, "no_evidence_abstain": int(not actual)}
    dcg = sum(v / np.log2(i + 2) for i,v in enumerate(flags))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(expected), len(actual))))
    return {"recall": sum(flags)/len(expected), "precision": sum(flags)/max(1,len(actual)),
            "mrr": next((1/(i+1) for i,v in enumerate(flags) if v),0),
            "ndcg": float(dcg/ideal) if ideal else 0, "no_evidence_abstain": None}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project", default=str(ROOT))
    p.add_argument("--out", required=True)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--backend",choices=["chroma","exact","hnsw"],default="chroma")
    p.add_argument("--lexical",choices=["tfidf","bm25"],default="bm25")
    p.add_argument("--sequential",action="store_true")
    p.add_argument("--real-embeddings",action="store_true")
    p.add_argument("--no-cache",action="store_true")
    p.add_argument("--no-adaptive",action="store_true")
    a=p.parse_args()
    sys.path.insert(0, a.project)
    # Baseline imported SentenceTransformer eagerly even though the benchmark
    # injects a fixture embedding. Stub only that unused import if unavailable.
    if not a.real_embeddings:
        import importlib.util, types
        if importlib.util.find_spec("sentence_transformers") is None:
            module = types.ModuleType("sentence_transformers")
            def unavailable(*args, **kwargs):
                raise RuntimeError("Real embeddings not installed; fixture benchmark only")
            module.SentenceTransformer = unavailable
            sys.modules["sentence_transformers"] = module
    from src.loaders import load_paths
    from src.chunking import split_documents
    from src.vector_store import VectorStore
    from src.retriever import RAGRetriever
    from src.rag import RAGPipeline
    from src.config import RAGConfig
    if a.real_embeddings:
        from src.embeddings import EmbeddingManager
        embed=EmbeddingManager()
    else:
        embed=FixtureEmbedding()
    cases=json.loads((ROOT/"data/benchmark_questions.json").read_text())
    docs=split_documents(load_paths(sorted((ROOT/"data/benchmark_documents").glob("*.md")),enable_vision=False))
    rows=[]
    with tempfile.TemporaryDirectory() as directory:
        if a.backend=="chroma":
            store=VectorStore("benchmark_docs",directory)
        else:
            from src.ann import FaissStore
            store=FaissStore(directory, mode=a.backend)
        store.add_documents(docs,embed.encode([d.page_content for d in docs]))
        import inspect
        opts={}
        if "config" in inspect.signature(RAGRetriever).parameters:
            opts["config"]=RAGConfig(lexical_backend=a.lexical, parallel_retrieval=not a.sequential,cache_ttl_seconds=0 if a.no_cache else 600,adaptive_routing=not a.no_adaptive)
        retriever=RAGRetriever(store,embed,**opts)
        pipeline=RAGPipeline(retriever,None)
        for repeat in range(a.repeats):
            for c in cases["cases"]:
                start=time.perf_counter()
                try:
                    result=pipeline.prepare(c["question"],top_k=5,score_threshold=.30)
                    actual=[s["source"] for s in result.sources]
                    row={"query_id":c["id"],"category":c["category"],"repeat":repeat,
                         "latency_ms":(time.perf_counter()-start)*1000,"sources":actual,
                         "error":None,**metrics(actual,c["sources"])}
                except Exception as exc:
                    row={"query_id":c["id"],"category":c["category"],"repeat":repeat,"latency_ms":(time.perf_counter()-start)*1000,"error":type(exc).__name__}
                rows.append(row)
    success=[r for r in rows if not r["error"]]
    lat=[r["latency_ms"] for r in success]
    summary={"dataset_version":cases["version"],"mode":"retrieval_only","embedding_model":embed.model_name,"backend":a.backend,
             "lexical":a.lexical if opts else "baseline_tfidf","parallel":not a.sequential if opts else False,
             "cache_enabled":not a.no_cache if opts else False,"adaptive":not a.no_adaptive if opts else False,"python":platform.python_version(),"platform":platform.platform(),"count":len(rows),"errors":len(rows)-len(success),
             "p50_ms":float(np.percentile(lat,50)) if lat else None,"p95_ms":float(np.percentile(lat,95)) if len(lat)>=20 else None,
             "first_pass_p50_ms":float(np.median([r["latency_ms"] for r in success if r["repeat"]==0])) if success else None,
             "generation_quality":None,"ttft":None,"token_cost":None}
    for k in ("recall","precision","mrr","ndcg","no_evidence_abstain"):
        vals=[r[k] for r in success if r.get(k) is not None]
        summary[k]=float(np.mean(vals)) if vals else None
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"summary":summary,"rows":rows},indent=2))
    with out.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()

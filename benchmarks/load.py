"""Local retrieval-only concurrent benchmark; no paid calls or production claim."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run import FixtureEmbedding
from src.loaders import load_paths
from src.chunking import split_documents
from src.vector_store import VectorStore
from src.retriever import RAGRetriever
from src.config import RAGConfig
from src.observability import percentile
from src.rag import RAGPipeline

def main():
    p=argparse.ArgumentParser();p.add_argument("--users",type=int,nargs="+",default=[1,5,10]);p.add_argument("--requests",type=int,default=30);p.add_argument("--out",default="reports/load.json");a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    cases=json.loads((root/"data/benchmark_questions.json").read_text())["cases"]
    embed=FixtureEmbedding();docs=split_documents(load_paths(sorted((root/"data/benchmark_documents").glob("*.md")),enable_vision=False))
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        store=VectorStore("load_test",tmp);store.add_documents(docs,embed.encode([d.page_content for d in docs]))
        retriever=RAGRetriever(store,embed,RAGConfig(cache_ttl_seconds=0))
        pipeline=RAGPipeline(retriever,None)
        def job(i):
            begin=time.perf_counter()
            try:pipeline.prepare(cases[i%len(cases)]["question"]);error=False
            except Exception:error=True
            return (1000*(time.perf_counter()-begin),error)
        for users in a.users:
            begin=time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
                rows=list(pool.map(job,range(a.requests)))
            elapsed=time.perf_counter()-begin
            good=[ms for ms,error in rows if not error]
            results.append({"concurrency":users,"requests":len(rows),"errors":len(rows)-len(good),"requests_per_second":len(rows)/elapsed,"p50_ms":percentile(good,.5),"p95_ms":percentile(good,.95)})
    output={"scope":"fixture embeddings, Chroma retrieval/prepare only, no Groq or real users","results":results}
    Path(a.out).write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))
if __name__=="__main__":main()

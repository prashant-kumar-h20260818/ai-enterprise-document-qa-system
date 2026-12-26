from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Dict, List
import re
from threading import RLock
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from .config import RAGConfig
from .security import allowed
from .cache import TTLCache, key

def cosine_distance_to_similarity(distance: float) -> float:
    return 1.0-float(distance)

def tokens(text):
    return [t for t in re.findall(r"[\w]+(?:-[\w]+)*",text.lower()) if t not in ENGLISH_STOP_WORDS]

def span(trace,name):
    return trace.stage(name) if trace else nullcontext()

class RAGRetriever:
    """Chroma or optional FAISS + BM25/TF-IDF, concurrent weighted RRF."""
    def __init__(self, vector_store, embedding_manager, config=None, scope=None, index_version=None):
        self.vector_store=vector_store;self.embedding_manager=embedding_manager
        self.config=config or RAGConfig();self.scope=scope
        self.index_version=index_version or key(vector_store.get_all_documents().get("ids",[]))
        self.cache=TTLCache(self.config.cache_size,self.config.cache_ttl_seconds)
        corpus=vector_store.get_all_documents()
        self.records=[{"id":str(i),"content":d or "","metadata":m or {}} for i,d,m in zip(corpus.get("ids",[]),corpus.get("documents",[]),corpus.get("metadatas",[])) if allowed(m or {},scope)]
        self._by_id={r["id"]:r for r in self.records}
        self.reranker=None
        self._lexical_indexes={}
        self._lexical_lock=RLock()

    def _lexical_candidates(self, query, candidate_k, filters=None):
        records=[r for r in self.records if allowed(r["metadata"], self.scope, filters)]
        if not records:return []
        docs=[r["content"] for r in records]
        filter_key=key(filters)
        with self._lexical_lock:
            compiled=self._lexical_indexes.get(filter_key)
            if compiled is None:
                if self.config.lexical_backend=="bm25":
                    from rank_bm25 import BM25Okapi
                    texts=[tokens(d) for d in docs]
                    if not any(texts):return []
                    bm=BM25Okapi(texts)
                    for term,idf in bm.idf.items():bm.idf[term]=max(.05,idf)
                    compiled=(bm,texts)
                else:
                    try:
                        tf=TfidfVectorizer(lowercase=True,stop_words="english",ngram_range=(1,2),sublinear_tf=True)
                        compiled=(tf,tf.fit_transform(docs))
                    except ValueError:return []
                if len(self._lexical_indexes)>=16:self._lexical_indexes.clear()
                self._lexical_indexes[filter_key]=compiled
        if self.config.lexical_backend=="bm25":
            bm,texts=compiled
            terms=list(dict.fromkeys(tokens(query)))
            if not terms:return []
            raw=np.asarray(bm.get_scores(terms))
            coverage=np.asarray([len(set(terms)&set(t))/len(terms) for t in texts])
            scores=raw/max(float(raw.max()),1e-12)*coverage
        else:
            tf,matrix=compiled
            scores=(matrix@tf.transform([query]).T).toarray().ravel()
        order=sorted(range(len(records)),key=lambda i:(-float(scores[i]),records[i]["id"]))
        return [{**records[i],"lexical_score":float(scores[i])} for i in order[:candidate_k] if scores[i]>0]

    def _dense(self,query,k,filters,trace):
        with span(trace,"query_embedding"):
            v=self.embedding_manager.encode([query])[0]
        with span(trace,"vector_retrieval"):
            if self.scope:
                filters=dict(filters or {})
                if "tenant" in filters and filters["tenant"]!=self.scope.tenant:return []
                filters["tenant"]=self.scope.tenant
            # Ask store for authorized-filtered candidates where supported.
            # Mandatory local check below even if a backend mishandles filter.
            if filters:
                dense=self.vector_store.query(v,k,where=filters)
            else:
                dense=self.vector_store.query(v,k)
        result=[]
        for i,c,m,d in zip(dense.get("ids",[[]])[0],dense.get("documents",[[]])[0],dense.get("metadatas",[[]])[0],dense.get("distances",[[]])[0]):
            if str(i) in self._by_id and allowed(m or {},self.scope,filters):
                result.append({"id":str(i),"content":c or "","metadata":m or {},"distance":float(d),"similarity_score":cosine_distance_to_similarity(d),"lexical_score":0.0})
        return result

    def retrieve(self,query,top_k=5,score_threshold=.30,*,filters=None,trace=None,mode="hybrid"):
        query=query.strip()
        if not query or top_k<1:return []
        cache_key=key("retrieve",self.index_version,str(self.scope),filters,mode,query,top_k,score_threshold,self.config)
        with span(trace,"retrieval_cache"):
            cached=self.cache.get(cache_key)
        if cached is not None:
            if trace:trace.record(retrieval_cache_hit=True)
            return [r for r in cached if allowed(r["metadata"],self.scope,filters)]
        if trace:trace.record(retrieval_cache_hit=False)
        k=max(top_k,self.config.candidate_k)
        def dense():return self._dense(query,k,filters,trace)
        def sparse():
            with span(trace,"keyword_retrieval"):return self._lexical_candidates(query,k,filters)
        results={}; failures=[]
        funcs={"dense":dense,"lexical":sparse} if mode=="hybrid" else ({"dense":dense} if mode=="dense" else {"lexical":sparse})
        if self.config.parallel_retrieval and len(funcs)>1:
            pool=ThreadPoolExecutor(max_workers=2)
            futures={name:pool.submit(fn) for name,fn in funcs.items()}
            from concurrent.futures import wait
            done,pending=wait(futures.values(),timeout=self.config.retrieval_timeout)
            for name,f in futures.items():
                try:
                    if f not in done:raise TimeoutError(name)
                    results[name]=f.result()
                except Exception:failures.append(name)
            for f in pending:f.cancel()
            pool.shutdown(wait=False,cancel_futures=True)
        else:
            for name,fn in funcs.items():
                try:results[name]=fn()
                except Exception:failures.append(name)
        if len(failures)==len(funcs):raise RuntimeError("All retrieval channels failed")
        if trace:trace.record(retrieval_failures=failures)
        with span(trace,"fusion"):
            merged={}
            for channel,weight in [("dense",self.config.dense_weight),("lexical",self.config.lexical_weight)]:
                for rank,item in enumerate(results.get(channel,[]),1):
                    r=merged.setdefault(item["id"],{**item,"similarity_score":0.,"lexical_score":0.,"distance":1.,"hybrid_score":0.,"channels":[]})
                    if channel=="dense":r.update({k:item[k] for k in ("distance","similarity_score")})
                    else:r["lexical_score"]=item["lexical_score"]
                    r["hybrid_score"]+=weight/(self.config.rrf_constant+rank);r["channels"].append(channel)
            ranked=sorted(merged.values(),key=lambda r:(-r["hybrid_score"],-r["similarity_score"],r["id"]))
            ranked=[r for r in ranked if r["similarity_score"]>=score_threshold or r["lexical_score"]>=.15]
        if self.config.rerank_model and ranked:
            with span(trace,"reranking"):
                try:
                    if self.reranker is None:
                        from sentence_transformers import CrossEncoder
                        self.reranker=CrossEncoder(self.config.rerank_model)
                    candidates=ranked[:self.config.rerank_candidates]
                    scores=self.reranker.predict([(query,r["content"]) for r in candidates])
                    ranked=[r for _,r in sorted(zip(scores,candidates),key=lambda pair:float(pair[0]),reverse=True)]
                except Exception:
                    if trace:trace.record(reranking_fallback=True)
        for rank,r in enumerate(ranked[:top_k],1):
            r["rank"]=rank
            r["retrieval_mode"]="hybrid" if len(r["channels"])==2 else "semantic" if "dense" in r["channels"] else "lexical"
        final=ranked[:top_k]
        if not failures:self.cache.put(cache_key,final)
        return final

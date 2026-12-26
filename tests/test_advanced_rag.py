from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import io
import time
import numpy as np
import pytest
from langchain_core.documents import Document
from benchmarks.run import FixtureEmbedding
from src.cache import TTLCache, CachedEmbeddings
from src.config import RAGConfig
from src.observability import Trace, percentile
from src.retriever import RAGRetriever
from src.vector_store import VectorStore
from src.rag import RAGPipeline
from src.security import Scope, citation_valid
from src.ingestion import index_uploads
from src.routing import classify

class Upload(io.BytesIO):
    def __init__(self,name,data):
        super().__init__(data.encode()); self.name=name

@pytest.fixture
def store(tmp_path):
    embed=FixtureEmbedding()
    docs=[Document(page_content="Travel TRV-2026 accommodation limit INR 2500",metadata={"chunk_id":"a","source_file":"travel.md","tenant":"alice","department":"finance"}),
          Document(page_content="Leave entitlement 24 days",metadata={"chunk_id":"b","source_file":"leave.md","tenant":"alice"}),
          Document(page_content="Travel TRV-2026 confidential secret 123",metadata={"chunk_id":"c","source_file":"secret.md","tenant":"bob"})]
    store=VectorStore("test_docs",str(tmp_path))
    store.add_documents(docs,embed.encode([d.page_content for d in docs]))
    return store,embed

def test_scoped_hybrid_and_filters(store):
    s,e=store
    r=RAGRetriever(s,e,scope=Scope("alice","standard","finance"))
    result=r.retrieve("TRV-2026 accommodation limit",5,-1,filters={"department":"finance"})
    assert result and result[0]["id"]=="a"
    assert all(x["metadata"]["tenant"]=="alice" for x in result)
    assert all(x["id"]!="c" for x in r.retrieve("confidential secret",5,-1))

def test_retrieval_cache_trace(store):
    s,e=store;r=RAGRetriever(s,e,scope=Scope("alice","admin"))
    t=Trace();a=r.retrieve("leave entitlement",trace=t)
    t2=Trace();b=r.retrieve("leave entitlement",trace=t2)
    assert a==b and t2.finish()["retrieval_cache_hit"]
    assert any(x["stage"]=="query_embedding" for x in t.finish()["stages"])
    assert "leave entitlement" not in str(t.finish())

def test_cache_expiry_and_embedding_dedup():
    class Count(FixtureEmbedding):
        n=0
        def encode(self,texts,**kw):
            self.n+=len(texts);return super().encode(texts,**kw)
    e=Count();c=CachedEmbeddings(e,TTLCache(2,60))
    assert np.allclose(c.encode(["a","a"])[0],c.encode(["a"])[0]);assert e.n==1
    t=TTLCache(2,0);t.put("a",1);assert t.get("a") is None

def test_ann_persistence_and_filter(tmp_path):
    pytest.importorskip("faiss")
    from src.ann import FaissStore
    e=FixtureEmbedding()
    docs=[Document(page_content="annual leave",metadata={"chunk_id":"1","tenant":"alice"}),
          Document(page_content="travel accommodation",metadata={"chunk_id":"2","tenant":"bob"})]
    for mode in ("exact","hnsw"):
        path=tmp_path/mode;s=FaissStore(path,mode)
        s.add_documents(docs,e.encode([x.page_content for x in docs]))
        reopened=FaissStore(path,mode)
        assert reopened.count()==2
        assert reopened.query(e.encode(["annual leave"])[0],1)["ids"]==[["1"]]
        assert reopened.query(e.encode(["annual leave"])[0],2,where={"tenant":"bob"})["ids"]==[["2"]]

def test_incremental_ingestion_and_deletion(tmp_path):
    e=FixtureEmbedding()
    a,b=Upload("a.txt","Alpha annual leave"),Upload("b.txt","Beta travel")
    s,manifest,info=index_uploads([a,b],e,tenant="alice",directory=str(tmp_path))
    s2,m2,i2=index_uploads([a,Upload("b.txt","Changed travel")],e,tenant="alice",directory=str(tmp_path),old=manifest)
    assert i2["reused_files"]==1 and s.count()==2 and m2["a.txt"] is manifest["a.txt"]
    s3,m3,i3=index_uploads([a],e,tenant="alice",directory=str(tmp_path),old=m2)
    assert i3["removed_files"]==1 and s3.list_sources()==["a.txt"]
    with pytest.raises(ValueError):
        index_uploads([a,a],e,tenant="alice",directory=str(tmp_path),old=m3)
    assert s3.count()==1

class Provider:
    last_model_used="test-provider"
    def invoke(self,prompt):return SimpleNamespace(content="The policy specifies 24 days. [S1]",usage_metadata={"input_tokens":10,"output_tokens":7})
    def stream(self,prompt):
        yield SimpleNamespace(content="The policy ",usage_metadata=None)
        yield SimpleNamespace(content="specifies 24 days. [S1]",usage_metadata={"input_tokens":10,"output_tokens":7})

def test_streaming_citations_and_bounded_agentic(store):
    s,e=store
    cfg=replace(RAGConfig(),agentic_rag=True,max_retrieval_rounds=2)
    r=RAGRetriever(s,e,cfg,Scope("alice","admin"))
    p=RAGPipeline(r,Provider(),cfg)
    pieces=[];res=p.answer("Compare leave entitlement and travel accommodation",score_threshold=-1,stream_callback=pieces.append)
    assert res["answer"]=="".join(pieces)
    assert res["trace"]["ttft_ms"]>=0 and res["trace"]["input_tokens"]==10
    assert len([x for x in res["trace"]["stages"] if x["stage"]=="agentic_retrieval"])<=1
    assert citation_valid(res["answer"],res["sources"])
    assert not citation_valid("Claim [S999]",res["sources"])

def test_invalid_citation_abstention_and_ambiguous(store):
    s,e=store
    class Bad:
        def invoke(self,prompt):return SimpleNamespace(content="Wrong [S999]")
    p=RAGPipeline(RAGRetriever(s,e,scope=Scope("alice","admin")),Bad())
    output=p.answer("leave entitlement",score_threshold=-1)
    assert not output["sources"] and output["trace"]["status"]=="unverified"
    assert "clarify" in p.answer("What is the limit?")["answer"]
    assert classify("Compare A and B",5).category=="complex"

def test_parallel_channel_failure_fallback(store):
    s,e=store
    r=RAGRetriever(s,e,scope=Scope("alice","admin"))
    def fail(*a,**kw):raise RuntimeError("offline")
    r.vector_store.query=fail
    trace=Trace();result=r.retrieve("leave entitlement",trace=trace)
    assert result and trace.finish()["retrieval_failures"]==["dense"]

def test_stream_interruption_records_error(store):
    s,e=store
    class Broken:
        def stream(self,prompt):
            yield SimpleNamespace(content="partial")
            raise TimeoutError()
    traces=[]
    p=RAGPipeline(RAGRetriever(s,e,scope=Scope("alice","admin")),Broken(),trace_sink=traces.append)
    with pytest.raises(TimeoutError):p.answer("leave entitlement",score_threshold=-1,stream_callback=lambda x:None)
    assert traces[-1]["status"]=="error"

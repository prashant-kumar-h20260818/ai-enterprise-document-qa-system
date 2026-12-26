"""Optional local FAISS index. JSON metadata and atomic single-file snapshots.
Never unpickle untrusted indexes. Chroma remains default.
"""
from pathlib import Path
import json
import os
import tempfile
from threading import RLock
import numpy as np
from .security import allowed

class FaissStore:
    def __init__(self,directory,mode="hnsw",m=32,ef_construction=100,ef_search=64):
        if mode not in ("exact","hnsw"):raise ValueError("Invalid index mode")
        import faiss
        self.faiss=faiss;self.mode=mode;self.m=m;self.ef_construction=ef_construction;self.ef_search=ef_search
        self.path=Path(directory)/"faiss_snapshot.npz";self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=RLock();self.rows=[];self.vectors=None;self.index=None
        if self.path.exists():
            with np.load(self.path,allow_pickle=False) as f:
                self.rows=json.loads(str(f["rows"].item()));self.vectors=f["vectors"]
            self._rebuild()
    def _rebuild(self):
        if self.vectors is None or not len(self.vectors):self.index=None;return
        d=self.vectors.shape[1]
        if self.mode=="exact":self.index=self.faiss.IndexFlatIP(d)
        else:
            self.index=self.faiss.IndexHNSWFlat(d,self.m,self.faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction=self.ef_construction;self.index.hnsw.efSearch=self.ef_search
        self.index.add(self.vectors)
    def count(self):return len(self.rows)
    def reset(self):
        with self.lock:
            self.rows=[];self.vectors=None;self.index=None;self.path.unlink(missing_ok=True)
    def add_documents(self,documents,embeddings):
        if len(documents)!=len(embeddings):raise ValueError("Embedding count mismatch")
        if not documents:return
        with self.lock:
            data={r["id"]:(r,v) for r,v in zip(self.rows,self.vectors if self.vectors is not None else [])}
            for d,v in zip(documents,embeddings):
                i=str(d.metadata["chunk_id"])
                data[i]=({"id":i,"content":d.page_content,"metadata":dict(d.metadata)},v)
            rows=[r for r,v in data.values()]
            vectors=np.ascontiguousarray([v for r,v in data.values()],dtype=np.float32)
            self.faiss.normalize_L2(vectors)
            old=(self.rows,self.vectors,self.index)
            self.rows,self.vectors=rows,vectors
            try:
                self._rebuild()
                with tempfile.NamedTemporaryFile(dir=self.path.parent,suffix=".npz",delete=False) as f:
                    temp=f.name
                    try:
                        np.savez(f,vectors=vectors,rows=json.dumps(rows)); f.flush();os.fsync(f.fileno())
                        os.replace(temp,self.path)
                    finally:
                        if os.path.exists(temp):os.unlink(temp)
            except Exception:
                self.rows,self.vectors,self.index=old;raise
    def get_all_documents(self):
        return {"ids":[r["id"] for r in self.rows],"documents":[r["content"] for r in self.rows],"metadatas":[r["metadata"] for r in self.rows]}
    def list_sources(self):
        return sorted({r["metadata"].get("source_file","unknown") for r in self.rows})
    def query(self,query_embedding,top_k,where=None):
        with self.lock:
            result={"ids":[[]],"documents":[[]],"metadatas":[[]],"distances":[[]]}
            if self.index is None or top_k<=0:return result
            q=np.ascontiguousarray([query_embedding],dtype=np.float32);self.faiss.normalize_L2(q)
            if where:
                indices=[i for i,r in enumerate(self.rows) if allowed(r["metadata"],filters=where)]
                if not indices:return result
                local=self.faiss.IndexFlatIP(self.vectors.shape[1]);local.add(self.vectors[indices])
                scores,idx=local.search(q,min(top_k,len(indices)));ids=[indices[i] for i in idx[0] if i>=0]
            else:
                scores,idx=self.index.search(q,min(top_k,len(self.rows)));ids=[int(i) for i in idx[0] if i>=0]
            for i,s in zip(ids,scores[0]):
                r=self.rows[i];result["ids"][0].append(r["id"]);result["documents"][0].append(r["content"]);result["metadatas"][0].append(r["metadata"]);result["distances"][0].append(1-float(s))
            return result

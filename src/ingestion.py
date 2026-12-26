"""Incremental session snapshots: unchanged files reuse extracted chunks/vectors.
A fresh index is published only when complete, preserving the previous index on error.
"""
import hashlib
from pathlib import Path
from uuid import uuid4
from .chunking import split_documents
from .loaders import load_uploaded_files, SUPPORTED_EXTENSIONS
from .vector_store import VectorStore

def index_uploads(files, embed, *, tenant, directory, old=None, chunk_size=1000, chunk_overlap=200,
                  api_key="",vision_model="",enable_vision=False,max_vision_items=20,max_upload_bytes=30*1024*1024,
                  backend="chroma"):
    old=old or {}
    files=list(files)
    if not files:raise ValueError("No files selected")
    next_manifest={};all_chunks=[];vectors=[];counts={};reused=0
    for upload in files:
        name=Path(upload.name).name
        if name in next_manifest:raise ValueError("Duplicate upload filename: "+name)
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:raise ValueError("Unsupported file type")
        content=upload.getvalue()
        if len(content)>max_upload_bytes:raise ValueError("File exceeds configured limit")
        digest=hashlib.sha256(content).hexdigest()
        signature=(digest,chunk_size,chunk_overlap,embed.model_name,enable_vision,vision_model,max_vision_items)
        previous=old.get(name)
        if previous and previous["signature"]==signature:
            entry=previous;reused+=1
        else:
            docs=load_uploaded_files([upload],api_key=api_key,vision_model=vision_model,enable_vision=enable_vision,max_vision_items=max_vision_items)
            if not docs:raise ValueError("No extractable content: "+name)
            chunks=split_documents(docs,chunk_size,chunk_overlap)
            for c in chunks:
                c.metadata.update({"tenant":tenant,"document_version":digest,"access_scope":"session","parent_document_id":name})
            entry={"signature":signature,"chunks":chunks,"vectors":embed.encode([c.page_content for c in chunks]),
                   "units":len(docs),"types":[d.metadata.get("content_type","text") for d in docs]}
        next_manifest[name]=entry
        all_chunks.extend(entry["chunks"]);vectors.extend(entry["vectors"])
        for t in entry["types"]:counts[t]=counts.get(t,0)+1
    if not all_chunks:raise ValueError("No chunks")
    import numpy as np
    version=uuid4().hex
    if backend=="chroma":
        store=VectorStore("rag_"+tenant+"_"+version[:12],directory)
    else:
        from .ann import FaissStore
        store=FaissStore(Path(directory)/tenant/version,mode=backend)
    try:store.add_documents(all_chunks,np.asarray(vectors,dtype=np.float32))
    except Exception:
        store.reset();raise
    return store,next_manifest,{"files":len(files),"units":sum(e["units"] for e in next_manifest.values()),
                                "chunks":len(all_chunks),"sources":store.list_sources(),"content_types":counts,
                                "reused_files":reused,"removed_files":len(set(old)-set(next_manifest)),"index_version":version}

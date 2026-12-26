"""Bounded, per-session TTL cache. Never share tenant response caches."""
import hashlib
import json
import re
import time
from collections import OrderedDict
from threading import RLock
from copy import deepcopy
import numpy as np

def key(*parts):
    return hashlib.sha256(json.dumps(parts,sort_keys=True,default=str).encode()).hexdigest()

class TTLCache:
    def __init__(self, maxsize=512, ttl=600):
        self.maxsize=max(1,int(maxsize)); self.ttl=max(0,float(ttl))
        self.data=OrderedDict(); self.lock=RLock(); self.hits=0; self.misses=0
    def get(self,k):
        with self.lock:
            item=self.data.get(k)
            if item and item[0]>time.monotonic():
                self.data.move_to_end(k);self.hits+=1;return deepcopy(item[1])
            self.data.pop(k,None);self.misses+=1;return None
    def put(self,k,value):
        with self.lock:
            self.data[k]=(time.monotonic()+self.ttl,deepcopy(value))
            self.data.move_to_end(k)
            while len(self.data)>self.maxsize:self.data.popitem(last=False)
    def clear(self):
        with self.lock:self.data.clear()

class CachedEmbeddings:
    """Session scoped, versioned, batched document/query embedding reuse."""
    def __init__(self, backend, cache):
        self.backend=backend; self.cache=cache
        self.model_name=backend.model_name
    @property
    def dimension(self):return self.backend.dimension
    def encode(self,texts,**kwargs):
        texts=list(texts)
        if not texts:return np.empty((0,self.dimension),dtype=np.float32)
        values=[]; missing={}
        for i,text in enumerate(texts):
            k=key("embedding", self.model_name,text)
            v=self.cache.get(k);values.append(v)
            if v is None:missing.setdefault(k,(text,[]))[1].append(i)
        if missing:
            vectors=self.backend.encode([x[0] for x in missing.values()],**kwargs)
            for (k,(_,indices)),v in zip(missing.items(),vectors):
                self.cache.put(k,v)
                for i in indices:values[i]=v
        return np.asarray(values,dtype=np.float32)

def conservative_signature(question):
    # Only equivalent punctuation/case/whitespace normalization. Do not rely on
    # high cosine similarity alone for negations, numbers or entity differences.
    return " ".join(question.casefold().split())

def cache_eligible(question):
    # Response caching opt-in only, and restricted to generic questions.
    return bool(question.strip()) and not re.search(r"\b(my|me|mine|today|current|latest|tomorrow|password|secret|personal)\b|@|\d{5,}",question,re.I)

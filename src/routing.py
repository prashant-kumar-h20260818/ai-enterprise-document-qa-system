"""Lightweight deterministic routing with explicit reasons, no extra model calls."""
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Route:
    category: str
    retrieval: str
    top_k: int
    reason: str

def classify(question, top_k, enabled=True):
    q=question.lower()
    if not enabled:return Route("static","hybrid",top_k,"adaptive disabled")
    if re.search(r"\b(compare|contrast|across|relationship|synthesize|versus|conflict)\b",q):
        return Route("complex","hybrid",min(12,max(top_k,8)),"multi-document evidence")
    if re.search(r"\b(summarize|summary|overview)\b",q):
        return Route("summary","hybrid",min(12,max(top_k,7)),"broader evidence")
    if re.search(r"\b[A-Z]{2,}[\w]*-\d[\w-]*\b",question):
        return Route("identifier","hybrid",top_k,"preserve exact identifier")
    if re.fullmatch(r"(what is the limit|what about it|how much|why|when)\??",q.strip()):
        return Route("ambiguous","none",0,"missing entity or topic")
    return Route("factual","hybrid",top_k,"single lookup")

def subqueries(question, limit=3):
    # bounded deterministic refinement, not hidden chain-of-thought
    clean=re.sub(r"^(compare|contrast)\s+(the\s+)?","",question.strip(),flags=re.I)
    pieces=re.split(r"\s+(?:and|versus|vs\.?|compared with)\s+",clean,maxsplit=limit-1,flags=re.I)
    return [p.strip(" ?.") for p in pieces if p.strip(" ?.")] if len(pieces)>1 else []

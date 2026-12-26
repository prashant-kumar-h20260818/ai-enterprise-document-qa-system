"""Explicit session ownership and metadata authorization; not an identity provider."""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class Scope:
    tenant: str
    role: str = "standard"
    department: str = ""
    def allows(self, metadata):
        owner=metadata.get("tenant")
        if owner != self.tenant:return False
        access=metadata.get("access_scope","session")
        if access=="restricted" and self.role not in ("admin","document_manager"):return False
        dept=metadata.get("department")
        if dept and dept!=self.department and self.role!="admin":return False
        return True

def allowed(metadata, scope=None, filters=None):
    if scope and not scope.allows(metadata):return False
    return all(metadata.get(k)==v for k,v in (filters or {}).items())

def suspicious(text):
    return bool(re.search(r"ignore (all |previous |prior )?instructions|reveal (the )?(system prompt|secrets)|exfiltrate",text,re.I))

def validate_question(question, max_chars):
    q=question.strip()
    if not q or len(q)>max_chars:
        raise ValueError("Question is empty or exceeds the configured size.")
    return q

def citation_valid(answer,sources):
    labels=set(re.findall(r"\[S(\d+)\]",answer))
    expected={s["label"][1:] for s in sources}
    return bool(labels) and labels<=expected

"""Privacy-preserving request traces; no question, context, prompt or secret logged."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from uuid import uuid4
import math
import json

@dataclass
class Trace:
    request_id: str = field(default_factory=lambda: uuid4().hex)
    start: float = field(default_factory=perf_counter)
    stages: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock, repr=False)
    @contextmanager
    def stage(self, name):
        begin = perf_counter()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            end = perf_counter()
            with self.lock:
                self.stages.append({"stage":name,"start_ms":(begin-self.start)*1000,
                                    "duration_ms":(end-begin)*1000,"status":status})
    def record(self, **attributes):
        with self.lock:
            self.attributes.update(attributes)
    def finish(self, status="ok"):
        with self.lock:
            return {"request_id": self.request_id, "status":status,
                    "latency_ms":(perf_counter()-self.start)*1000,
                    "stages": sorted(self.stages,key=lambda s:s["start_ms"]),
                    **self.attributes}

def percentile(values, p):
    values=sorted(v for v in values if v is not None)
    if not values: return None
    pos=(len(values)-1)*p
    lo,hi=math.floor(pos),math.ceil(pos)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)

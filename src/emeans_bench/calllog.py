"""Per-call log of every k-means fit made inside a pipeline."""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass
class CallRecord:
    site: str
    variant: str
    n: int
    d: int
    k: int
    seconds: float
    inertia: float
    backend: str
    fallback: bool
    seed: int
    logging_seconds: float = 0.0  # inertia recomputed for this record; not in seconds


class CallLog:
    def __init__(self) -> None:
        self.records: list[CallRecord] = []

    def add(self, rec: CallRecord) -> None:
        self.records.append(rec)

    def total_seconds(self) -> float:
        return float(sum(r.seconds for r in self.records))

    def total_logging_seconds(self) -> float:
        return float(sum(r.logging_seconds for r in self.records))

    def to_frame(self) -> pd.DataFrame:
        cols = list(CallRecord.__dataclass_fields__)
        return pd.DataFrame([asdict(r) for r in self.records], columns=cols)

    def write(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(path, index=False)


def caller_site(depth: int) -> str:
    """Return "module:function" of a frame above the function that calls caller_site.

    depth=0 is the function calling caller_site itself; depth=1 is that function's caller.
    So a wrapper's fit() calling caller_site(1) gets the pipeline code that called fit().
    Returns "unknown:unknown" if the stack is not that deep.
    """
    try:
        f = sys._getframe(depth + 1)
    except ValueError:
        return "unknown:unknown"
    return f"{f.f_globals.get('__name__', '?')}:{f.f_code.co_name}"

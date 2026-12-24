"""Swap a pipeline's k-means class for a wrapped one, and always restore it."""
from __future__ import annotations

import sys
from contextlib import contextmanager

import sklearn.cluster

from .calllog import CallLog
from .wrapper import make_kmeans_class

SC3S_TARGETS = [(sklearn.cluster, "MiniBatchKMeans")]


def scimap_targets() -> list:
    import scimap.tools.cluster  # noqa: F401  (ensures the module is in sys.modules)
    return [(sys.modules["scimap.tools.cluster"], "KMeans")]


@contextmanager
def patched(targets: list, variant: str, log: CallLog):
    """Replace getattr(owner, attr) for each target with a wrapped class; restore every original on exit."""
    originals: list = []
    try:
        for owner, attr in targets:
            original = getattr(owner, attr)
            originals.append((owner, attr, original))
            setattr(owner, attr, make_kmeans_class(original, variant, log))
        yield
    finally:
        for owner, attr, original in reversed(originals):
            setattr(owner, attr, original)

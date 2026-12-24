"""sklearn-compatible k-means classes that swap in Meta's e-means (or time plain sklearn).

``make_kmeans_class(original, variant, log)`` returns a class that a pipeline can look up in place of
``sklearn.cluster.KMeans`` / ``MiniBatchKMeans``. Every ``fit`` is timed and logged to ``log``.
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np

from .calllog import CallLog, CallRecord, caller_site
from .metrics import inertia as _inertia
from .resources import Timer

VARIANTS = ("sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16")
DEFAULT_SEED = 1234          # NumpyEmeans/Emeans default, used when random_state is None
_H2D_CHUNK = 262144          # rows per host->device copy (bounds the pinned/staging footprint)
_SKIP_PREFIXES = ("sklearn", "emeans_bench.wrapper")


# ----------------------------------------------------------------------------- helpers
def _to_dense_array(X):
    """ndarray view of X (DataFrame/sparse/array-like) without changing dtype where avoidable."""
    if hasattr(X, "toarray"):
        return X.toarray()
    if hasattr(X, "to_numpy"):
        return X.to_numpy()
    return np.asarray(X)


def _as_float32(X) -> np.ndarray:
    """C-contiguous float32 ndarray; densifies sparse; never makes a float64 copy of float64 input."""
    return np.ascontiguousarray(_to_dense_array(X), dtype=np.float32)


class _RowsF32:
    """Row-sliceable float32 view of X (any input type) so metrics.inertia can chunk without a full copy."""

    def __init__(self, X) -> None:
        if hasattr(X, "tocsr"):
            X = X.tocsr()
        elif hasattr(X, "to_numpy"):
            X = X.to_numpy()
        else:
            X = np.asarray(X)
        self._X = X
        self.shape = X.shape

    def __getitem__(self, sl):
        part = self._X[sl]
        if hasattr(part, "toarray"):
            part = part.toarray()
        return np.asarray(part, dtype=np.float32)


def _site_depth() -> int:
    """caller_site depth (as seen from _site) of the first frame outside this module and sklearn.

    Stack from here: 0 _site_depth, 1 _site, 2 fit(), 3 fit's caller. caller_site(d) called from _site
    reaches frame d + 1 of this function, so frame index i maps to depth i - 1. fit_predict and sklearn's
    own wrappers sit between fit() and the pipeline and are skipped.
    """
    idx = 3
    while True:
        try:
            f = sys._getframe(idx)
        except ValueError:
            return 2
        mod = f.f_globals.get("__name__", "")
        if not (mod == "sklearn" or mod.startswith("sklearn.") or mod == _SKIP_PREFIXES[1]):
            return idx - 1
        idx += 1


def _site() -> str:
    return caller_site(_site_depth())


def _int_seed(random_state) -> int | None:
    """Seed for an int / integer-like random_state, else None. Raises for unsupported types."""
    if random_state is None:
        return DEFAULT_SEED
    if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool):
        return int(random_state)
    if isinstance(random_state, np.random.RandomState):
        return None
    raise ValueError(f"random_state must be None, int or numpy RandomState, got {type(random_state).__name__}")


def _log_seed(random_state) -> int:
    """Seed to log for calls that do not draw one (sklearn runs): the int, else -1. Never advances a RandomState."""
    return random_state if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool) else -1


def _draw_seed(random_state) -> int:
    """int -> itself; None -> 1234; RandomState -> randint(2**31 - 1), advancing it exactly once."""
    s = _int_seed(random_state)
    return int(random_state.randint(2**31 - 1)) if s is None else s


def _log_inertia(X, centers, labels) -> tuple[float, float]:
    """(inertia, seconds spent computing it): our own logging cost, kept apart from the k-means time."""
    with Timer(False) as t:
        inert = _inertia(_RowsF32(X), centers, labels)
    return inert, t.seconds


# ----------------------------------------------------------------------------- sklearn variant
def _make_sklearn_class(original: type, log: CallLog) -> type:
    class TimedKMeans(original):
        def fit(self, X, y=None, sample_weight=None):
            site = _site()
            with Timer(False) as t:
                super().fit(X, y, sample_weight=sample_weight)
            inert, log_seconds = _log_inertia(X, self.cluster_centers_, self.labels_)
            n, d = np.shape(X)
            log.add(CallRecord(site=site, variant="sklearn", n=int(n), d=int(d),
                               k=int(self.cluster_centers_.shape[0]), seconds=t.seconds, inertia=inert,
                               backend="sklearn", fallback=sample_weight is not None,
                               seed=_log_seed(getattr(self, "random_state", None)),
                               logging_seconds=log_seconds))
            return self

    TimedKMeans.__name__ = original.__name__
    TimedKMeans.__qualname__ = original.__qualname__
    return TimedKMeans


# ----------------------------------------------------------------------------- e-means variants
def _make_emeans_class(original: type, variant: str, log: CallLog) -> type:
    gpu = variant != "emeans-cpu"
    bf16 = variant == "emeans-gpu-bf16"
    sig_params = inspect.signature(original.__init__).parameters
    default_k = sig_params["n_clusters"].default if "n_clusters" in sig_params else 8

    def _to_device(Xf):
        import torch
        # Always float32 on device: e-means casts to bf16 itself (Emeans) or keeps fp32 (QuantizedEmeans).
        out = torch.empty(Xf.shape, dtype=torch.float32, device="cuda")
        for s in range(0, Xf.shape[0], _H2D_CHUNK):
            out[s:s + _H2D_CHUNK] = torch.from_numpy(Xf[s:s + _H2D_CHUNK]).to("cuda", non_blocking=False)
        return out

    def _new_em(d, k, seed):
        if gpu:
            os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
            if bf16:
                from faiss.contrib.e_means import Emeans
                return Emeans(d, k, seed=seed)  # default: CUDA fp32 input is cast to bf16 operands
            from faiss.contrib.e_means import QuantizedEmeans
            return QuantizedEmeans(d, k, seed=seed, quantizer=None)  # real fp32 search
        from faiss.contrib.e_means import NumpyEmeans
        return NumpyEmeans(d, k, seed=seed)

    want_rep = "bfloat16" if bf16 else "float32"

    def _check_representation(em) -> None:
        if gpu and em.recipe.get("representation") != want_rep:
            raise RuntimeError(f"{variant}: e-means ran in {em.recipe.get('representation')!r}, expected {want_rep!r}")

    def _backend(em) -> str:
        r = em.recipe
        if gpu:
            return f"{r.get('assignment_backend')}/{r.get('representation')}"
        return f"{r.get('backend', 'faiss')}/{r.get('representation', 'float32')}"

    class EMeansKMeans:
        def __init__(self, **kwargs) -> None:
            self._kwargs = dict(kwargs)

        # -- sklearn-ish parameter API
        def get_params(self, deep: bool = True) -> dict:
            return dict(self._kwargs)

        def set_params(self, **params):
            self._kwargs.update(params)
            return self

        @property
        def n_clusters(self) -> int:
            return int(self._kwargs.get("n_clusters", default_k))

        def __repr__(self) -> str:
            return f"{original.__name__}[{variant}]({self._kwargs})"

        # -- fitting
        def _fit_weighted_fallback(self, X, y, sample_weight, site):
            sk = original(**self._kwargs)
            with Timer(False) as t:
                sk.fit(X, y, sample_weight=sample_weight)
            for attr in ("labels_", "cluster_centers_", "inertia_", "n_iter_"):
                setattr(self, attr, getattr(sk, attr))
            inert, log_seconds = _log_inertia(X, sk.cluster_centers_, sk.labels_)
            n, d = np.shape(X)
            log.add(CallRecord(site=site, variant=variant, n=int(n), d=int(d),
                               k=int(sk.cluster_centers_.shape[0]), seconds=t.seconds, inertia=inert,
                               backend="sklearn", fallback=True,
                               seed=_log_seed(self._kwargs.get("random_state")),
                               logging_seconds=log_seconds))
            return self

        def fit(self, X, y=None, sample_weight=None):
            site = _site()
            if sample_weight is not None:  # e-means has no weight support: stay on sklearn, flagged
                return self._fit_weighted_fallback(X, y, sample_weight, site)

            seed = _draw_seed(self._kwargs.get("random_state"))  # before timing; advances a RandomState once
            k = self.n_clusters
            em = None
            with Timer(sync_cuda=gpu) as t:
                Xf = _as_float32(X)
                n, d = Xf.shape
                em = _new_em(d, k, seed)
                if gpu:
                    import torch
                    xt = _to_device(Xf)
                    try:
                        centers, _ = em.train(xt)
                        _check_representation(em)
                        _, labels = em.assign(xt)
                        centers = centers.detach().to("cpu", torch.float32).numpy()
                        labels = labels.detach().cpu().numpy()
                    finally:
                        del xt
                        torch.cuda.empty_cache()
                else:
                    centers, _ = em.train(Xf)
                    _, labels = em.assign(Xf)
            self._em = em
            self.cluster_centers_ = np.ascontiguousarray(centers, dtype=np.float32)
            self.labels_ = np.ascontiguousarray(labels, dtype=np.int64)
            self.n_iter_ = int(em.recipe.get("nepochs", 5))
            self.recipe_ = dict(em.recipe)
            inert, log_seconds = _log_inertia(Xf, self.cluster_centers_, self.labels_)
            self.inertia_ = float(inert)
            log.add(CallRecord(site=site, variant=variant, n=int(n), d=int(d), k=int(k), seconds=t.seconds,
                               inertia=self.inertia_, backend=_backend(em), fallback=False, seed=int(seed),
                               logging_seconds=log_seconds))
            return self

        def fit_predict(self, X, y=None, sample_weight=None):
            return self.fit(X, y, sample_weight=sample_weight).labels_

        def predict(self, X) -> np.ndarray:
            Xf = _as_float32(X)
            if gpu:
                import torch
                xt = _to_device(Xf)
                try:
                    _, labels = self._em.assign(xt)
                    return labels.detach().cpu().numpy().astype(np.int64, copy=False)
                finally:
                    del xt
                    torch.cuda.empty_cache()
            _, labels = self._em.assign(Xf)
            return np.asarray(labels, dtype=np.int64)

    EMeansKMeans.__name__ = original.__name__
    EMeansKMeans.__qualname__ = original.__name__
    return EMeansKMeans


def make_kmeans_class(original: type, variant: str, log: CallLog) -> type:
    """Class replacing ``original`` (sklearn KMeans/MiniBatchKMeans) for the given variant, logging to ``log``."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if variant == "sklearn":
        return _make_sklearn_class(original, log)
    return _make_emeans_class(original, variant, log)

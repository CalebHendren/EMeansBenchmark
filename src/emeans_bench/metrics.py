"""Clustering quality metrics used to compare k-means variants."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             normalized_mutual_info_score, silhouette_score)

_DROPPED_STR = {"None", "Unknown", "nan"}


def inertia(X, centers, labels=None, chunk: int = 65536) -> float:
    """Sum of squared distances to the assigned (or nearest, if labels is None) center, in float64.

    Works in chunks of rows so a full n x k distance matrix is never allocated.
    """
    centers = np.ascontiguousarray(centers, dtype=np.float64)
    c_sq = np.einsum("ij,ij->i", centers, centers)
    n = X.shape[0]
    total = 0.0
    for s in range(0, n, chunk):
        xb = np.asarray(X[s:s + chunk], dtype=np.float64)
        if labels is None:
            d = (xb @ centers.T) * -2.0
            d += c_sq
            idx = d.argmin(axis=1)
            x_sq = np.einsum("ij,ij->i", xb, xb)
            total += float(np.maximum(x_sq + d[np.arange(len(xb)), idx], 0.0).sum())
        else:
            diff = xb - centers[np.asarray(labels[s:s + chunk], dtype=np.int64)]
            total += float(np.einsum("ij,ij->", diff, diff))
    return float(total)


def label_metrics(pred, ref) -> dict[str, float]:
    """ARI, NMI, AMI of pred vs reference labels; rows with NaN/None/"None"/"Unknown"/"nan" ref are dropped."""
    r = pd.Series(np.asarray(ref, dtype=object) if not hasattr(ref, "astype") else ref).astype(object)
    s = r.astype(str).to_numpy()
    keep = ~(r.isna().to_numpy() | np.isin(s, list(_DROPPED_STR)))
    p, s = np.asarray(pred)[keep], s[keep]
    return {
        "ari": float(adjusted_rand_score(s, p)),
        "nmi": float(normalized_mutual_info_score(s, p)),
        "ami": float(adjusted_mutual_info_score(s, p)),
    }


def agreement(a, b) -> float:
    """ARI between two label vectors (permutation invariant)."""
    return float(adjusted_rand_score(np.asarray(a), np.asarray(b)))


def silhouette_sub(X, labels, n: int = 20000, seed: int = 0) -> float:
    """Silhouette score on a fixed random subsample of n rows (all rows if fewer)."""
    labels = np.asarray(labels)
    m = X.shape[0]
    if m > n:
        idx = np.sort(np.random.RandomState(seed).choice(m, n, replace=False))
        X, labels = X[idx], labels[idx]
    return float(silhouette_score(np.asarray(X), labels))

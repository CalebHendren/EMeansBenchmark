import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from emeans_bench.metrics import agreement, inertia, label_metrics, silhouette_sub


def test_inertia_matches_sklearn():
    X, _ = make_blobs(5000, 8, centers=5, random_state=0)
    km = KMeans(5, n_init=1, random_state=0).fit(X)
    assert inertia(X, km.cluster_centers_, km.labels_) == pytest.approx(km.inertia_, rel=1e-6)
    assert inertia(X, km.cluster_centers_) == pytest.approx(km.inertia_, rel=1e-6)


def test_inertia_chunking_invariant_and_float32_input():
    X, _ = make_blobs(1000, 4, centers=3, random_state=1)
    c = X[:3].copy()
    full = inertia(X, c, chunk=100000)
    assert inertia(X, c, chunk=97) == pytest.approx(full, rel=1e-9)
    assert inertia(X.astype(np.float32), c.astype(np.float32), chunk=97) == pytest.approx(full, rel=1e-4)
    assert isinstance(full, float)


def test_label_metrics_perfect_and_drops_unknown():
    ref = np.array(["a", "a", "b", "b", "Unknown"])
    pred = np.array([1, 1, 0, 0, 5])
    m = label_metrics(pred, ref)
    assert m == {"ari": 1.0, "nmi": 1.0, "ami": 1.0}


def test_label_metrics_drops_all_dropped_kinds_and_categorical():
    import pandas as pd

    ref = pd.Series(["a", "a", "b", "b", None, "None", "nan", np.nan, "Unknown"], dtype="category")
    pred = np.array([0, 0, 1, 1, 0, 1, 0, 1, 9])
    assert label_metrics(pred, ref)["ari"] == 1.0
    ref_obj = np.array(["a", "a", "b", "b", None, np.nan], dtype=object)
    assert label_metrics(np.array([0, 0, 1, 1, 7, 8]), ref_obj)["ari"] == 1.0


def test_label_metrics_imperfect_is_below_one():
    m = label_metrics(np.array([0, 1, 0, 1]), np.array(["a", "a", "b", "b"]))
    assert m["ari"] < 1.0


def test_agreement_permutation_invariant():
    assert agreement([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0


def test_silhouette_sub_fixed_subsample_deterministic():
    X, y = make_blobs(3000, 5, centers=3, random_state=0)
    a = silhouette_sub(X, y, n=500, seed=0)
    assert a == silhouette_sub(X, y, n=500, seed=0)
    assert 0.5 < a <= 1.0
    # n larger than data: uses all rows
    assert -1.0 <= silhouette_sub(X[:50], y[:50], n=500) <= 1.0

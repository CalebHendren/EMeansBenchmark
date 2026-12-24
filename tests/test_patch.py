import sys

import numpy as np
import pytest
import sklearn.cluster as skc
from sklearn.datasets import make_blobs

from emeans_bench.calllog import CallLog
from emeans_bench.patch import SC3S_TARGETS, patched, scimap_targets


def test_patch_restores_on_error():
    orig = skc.MiniBatchKMeans
    with pytest.raises(RuntimeError):
        with patched([(skc, "MiniBatchKMeans")], "emeans-cpu", CallLog()):
            assert skc.MiniBatchKMeans is not orig
            raise RuntimeError
    assert skc.MiniBatchKMeans is orig


def test_patch_restores_on_normal_exit_and_swaps_class():
    orig = skc.MiniBatchKMeans
    log = CallLog()
    with patched(SC3S_TARGETS, "emeans-cpu", log):
        from sklearn.cluster import MiniBatchKMeans  # what sc3s does at call time
        assert MiniBatchKMeans is not orig
        MiniBatchKMeans(n_clusters=3, random_state=0).fit(np.random.rand(200, 3))
    assert skc.MiniBatchKMeans is orig
    assert len(log.records) == 1 and log.records[0].variant == "emeans-cpu"


def test_patch_restores_all_targets_even_if_second_fails():
    class Owner:
        KMeans = skc.KMeans
    orig_a, orig_b = skc.MiniBatchKMeans, Owner.KMeans
    with pytest.raises(AttributeError):
        with patched([(skc, "MiniBatchKMeans"), (Owner, "KMeans"), (Owner, "Missing")], "sklearn", CallLog()):
            pass
    assert skc.MiniBatchKMeans is orig_a and Owner.KMeans is orig_b


def test_patch_restores_after_exception_inside_fit():
    orig = skc.MiniBatchKMeans
    with pytest.raises(Exception):
        with patched(SC3S_TARGETS, "emeans-cpu", CallLog()):
            skc.MiniBatchKMeans(n_clusters=99, random_state=0).fit(np.random.rand(5, 2))
    assert skc.MiniBatchKMeans is orig


def test_targets_shape():
    assert SC3S_TARGETS == [(skc, "MiniBatchKMeans")]


def test_scimap_targets():
    pytest.importorskip("scimap")
    t = scimap_targets()
    assert t == [(sys.modules["scimap.tools.cluster"], "KMeans")]
    mod, attr = t[0]
    orig = getattr(mod, attr)
    assert orig is skc.KMeans
    log = CallLog()
    with patched(t, "emeans-cpu", log):
        assert mod.KMeans is not orig
        assert skc.KMeans is orig  # only scimap's own reference is swapped
    assert mod.KMeans is orig


def test_sc3s_trials_run_unmodified_under_patch():
    sc3s_cluster = pytest.importorskip("sc3s._cluster")
    X, y = make_blobs(1500, 10, centers=4, random_state=0)
    log = CallLog()
    with patched(SC3S_TARGETS, "emeans-cpu", log):
        out = sc3s_cluster.run_trials_miniBatchKMeans(
            X, n_clusters=4, d_range=[5, 10], n_runs=2, batch_size=100,
            random_state=np.random.RandomState(0))
    assert len(out) == 4 and len(log.records) == 4
    assert {r.site for r in log.records} == {"sc3s._cluster:run_trials_miniBatchKMeans"}
    assert len({r.seed for r in log.records}) == 4
    assert all(r.backend == "faiss/float32" and not r.fallback for r in log.records)


def test_scimap_kmeans_call_site_under_patch():
    pytest.importorskip("scimap")
    import pandas as pd
    t = scimap_targets()
    mod = t[0][0]
    X, _ = make_blobs(300, 4, centers=3, random_state=0)
    log = CallLog()
    with patched(t, "emeans-cpu", log):
        km = mod.KMeans(n_clusters=3, random_state=0, n_init=10).fit(pd.DataFrame(X))
    assert log.records[0].k == 3 and km.labels_.dtype == np.int64

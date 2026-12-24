import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from emeans_bench.calllog import CallLog
from emeans_bench.metrics import inertia
from emeans_bench.wrapper import make_kmeans_class

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    HAS_CUDA = False

EMEANS_VARIANTS = ["emeans-cpu"] + (["emeans-gpu-fp32", "emeans-gpu-bf16"] if HAS_CUDA else [])
GPU_VARIANTS = [v for v in EMEANS_VARIANTS if "gpu" in v]
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")


def test_cuda_present_so_gpu_variants_run():
    # guard: this benchmark's tests must exercise the GPU variants, not skip them
    assert HAS_CUDA, "CUDA unavailable: GPU variants would be silently untested"


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_fit_contract(variant):
    X, y = make_blobs(20000, 16, centers=8, random_state=0)
    cls = make_kmeans_class(MiniBatchKMeans, variant, CallLog())
    km = cls(n_clusters=8, batch_size=100, random_state=np.random.RandomState(0)).fit(X)
    assert km.labels_.dtype == np.int64 and km.labels_.shape == (20000,)
    assert isinstance(km.labels_, np.ndarray)
    assert km.cluster_centers_.shape == (8, 16)
    assert isinstance(km.cluster_centers_, np.ndarray) and km.cluster_centers_.dtype == np.float32
    assert type(km.inertia_) is float
    assert isinstance(km.n_iter_, int) and km.n_iter_ == 5
    assert isinstance(km.recipe_, dict)
    assert adjusted_rand_score(y, km.labels_) > 0.95
    assert np.array_equal(km.predict(X), km.labels_)
    assert km.predict(X).dtype == np.int64
    assert str(km.labels_[0]) == str(int(km.labels_[0]))  # scimap does str(label)


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_fit_returns_self_and_fit_predict(variant):
    X, _ = make_blobs(3000, 4, centers=4, random_state=0)
    km = make_kmeans_class(KMeans, variant, CallLog())(n_clusters=4, random_state=1, n_init=10)
    assert km.fit(X) is km
    lab = km.fit_predict(X)
    assert lab.dtype == np.int64 and np.array_equal(lab, km.labels_)


def test_sklearn_variant_leaves_sklearn_results_untouched():
    X, _ = make_blobs(2000, 4, centers=4, random_state=0)
    ref = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    cls = make_kmeans_class(KMeans, "sklearn", CallLog())
    assert issubclass(cls, KMeans)
    km = cls(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert np.array_equal(km.labels_, ref.labels_)
    # sklearn itself is not bit-reproducible across runs (threaded reductions): compare to float noise
    assert np.allclose(km.cluster_centers_, ref.cluster_centers_, rtol=1e-9)
    assert km.inertia_ == pytest.approx(ref.inertia_, rel=1e-9)
    assert km.get_params()["n_init"] == 10


def test_sklearn_variant_logs():
    log = CallLog()
    cls = make_kmeans_class(KMeans, "sklearn", log)
    cls(n_clusters=3, n_init=10, random_state=0).fit(np.random.rand(300, 2))
    r = log.records[0]
    assert r.variant == "sklearn" and r.k == 3 and r.n == 300 and r.d == 2
    assert r.backend == "sklearn" and r.fallback is False and r.seed == 0 and r.seconds > 0


def test_sklearn_variant_logged_inertia_is_recomputed_same_as_emeans():
    X, _ = make_blobs(3000, 5, centers=4, random_state=2)
    log = CallLog()
    km = make_kmeans_class(KMeans, "sklearn", log)(n_clusters=4, n_init=3, random_state=0).fit(X)
    expect = inertia(X.astype(np.float32), km.cluster_centers_, km.labels_)
    assert log.records[0].inertia == pytest.approx(expect, rel=1e-9)
    assert log.records[0].inertia == pytest.approx(km.inertia_, rel=1e-4)


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_logged_inertia_matches_metric(variant):
    X, _ = make_blobs(4000, 8, centers=5, random_state=0)
    log = CallLog()
    km = make_kmeans_class(MiniBatchKMeans, variant, log)(n_clusters=5, random_state=0).fit(X)
    r = log.records[0]
    assert r.inertia == km.inertia_
    assert r.inertia == pytest.approx(inertia(X.astype(np.float32), km.cluster_centers_, km.labels_), rel=1e-12)
    assert (r.n, r.d, r.k, r.fallback, r.variant) == (4000, 8, 5, False, variant)
    assert r.seed == 0 and r.seconds > 0


def test_backend_recorded():
    X, _ = make_blobs(3000, 4, centers=3, random_state=0)
    for variant in EMEANS_VARIANTS:
        log = CallLog()
        make_kmeans_class(MiniBatchKMeans, variant, log)(n_clusters=3, random_state=0).fit(X)
        assert log.records[0].backend == ("faiss/float32" if variant == "emeans-cpu" else {"emeans-gpu-fp32": "triton/float32", "emeans-gpu-bf16": "triton/bfloat16"}[variant])


def test_sample_weight_falls_back_to_sklearn():
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", log)
    X = np.random.RandomState(0).rand(500, 4)
    cls(n_clusters=5, random_state=0).fit(X, sample_weight=np.ones(500))
    assert log.records[-1].fallback is True and log.records[-1].backend == "sklearn"


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_sample_weight_is_honoured_not_dropped(variant):
    rs = np.random.RandomState(0)
    X = rs.rand(600, 3)
    w = rs.rand(600) * 10
    kw = dict(n_clusters=4, batch_size=64, random_state=7)
    ref = MiniBatchKMeans(**kw).fit(X, sample_weight=w)
    log = CallLog()
    km = make_kmeans_class(MiniBatchKMeans, variant, log)(**kw).fit(X, sample_weight=w)
    # weighted result must equal sklearn's own weighted fit (sklearn itself varies at ULP level run to run)
    assert np.allclose(km.cluster_centers_, ref.cluster_centers_, rtol=1e-9)
    assert np.array_equal(km.labels_, ref.labels_)
    assert km.inertia_ == pytest.approx(ref.inertia_, rel=1e-9) and km.n_iter_ == ref.n_iter_
    unweighted = MiniBatchKMeans(**kw).fit(X)
    assert not np.allclose(km.cluster_centers_, unweighted.cluster_centers_)  # weights really applied
    r = log.records[-1]
    assert r.fallback is True and r.backend == "sklearn" and r.variant == variant and r.seed == 7


def test_fallback_uses_original_constructor_args_and_shared_randomstate():
    X = np.random.RandomState(0).rand(300, 3)
    w = np.random.RandomState(1).rand(300)
    a, b = np.random.RandomState(5), np.random.RandomState(5)
    ref = MiniBatchKMeans(n_clusters=3, batch_size=50, random_state=a).fit(X, sample_weight=w)
    km = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", CallLog())(
        n_clusters=3, batch_size=50, random_state=b).fit(X, sample_weight=w)
    assert np.allclose(ref.cluster_centers_, km.cluster_centers_, rtol=1e-9)
    assert np.array_equal(a.get_state()[1], b.get_state()[1]) and a.get_state()[2] == b.get_state()[2]


def test_seed_reproducible_from_randomstate():
    X, _ = make_blobs(5000, 8, centers=6, random_state=1)
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", CallLog())
    a = cls(n_clusters=6, random_state=np.random.RandomState(3)).fit(X).labels_
    b = cls(n_clusters=6, random_state=np.random.RandomState(3)).fit(X).labels_
    assert np.array_equal(a, b)


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_shared_randomstate_advances_once_and_gives_distinct_seeds(variant):
    X, _ = make_blobs(2000, 4, centers=3, random_state=1)
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, variant, log)
    rs = np.random.RandomState(11)
    ref = np.random.RandomState(11)
    expected = []
    for _ in range(3):
        cls(n_clusters=3, batch_size=100, random_state=rs).fit(X)
        expected.append(ref.randint(2**31 - 1))
    seeds = [r.seed for r in log.records]
    assert seeds == expected and len(set(seeds)) == 3
    assert np.array_equal(rs.get_state()[1], ref.get_state()[1]) and rs.get_state()[2] == ref.get_state()[2]


def test_int_and_none_seed():
    X, _ = make_blobs(1000, 4, centers=3, random_state=1)
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", log)
    cls(n_clusters=3, random_state=42).fit(X)
    cls(n_clusters=3, random_state=np.int64(43)).fit(X)
    cls(n_clusters=3).fit(X)
    assert [r.seed for r in log.records] == [42, 43, 1234]
    assert all(type(r.seed) is int for r in log.records)


def test_bad_random_state_raises():
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", CallLog())
    with pytest.raises((TypeError, ValueError)):
        cls(n_clusters=3, random_state="x").fit(np.random.rand(100, 2))


def test_too_many_clusters_raises_not_silent_fallback():
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", log)
    with pytest.raises(Exception):
        cls(n_clusters=50, random_state=0).fit(np.random.rand(10, 2))
    assert log.records == []


def test_unknown_variant():
    with pytest.raises(ValueError):
        make_kmeans_class(KMeans, "bogus", CallLog())


def test_as_float32_no_float64_copy_and_contiguous():
    import tracemalloc
    from emeans_bench.wrapper import _as_float32
    base = np.random.RandomState(0).randint(0, 2, size=(100000, 40)).astype(np.float64)
    view = base[:, :30]  # non-contiguous slice, like sc3s data[:, :d]
    tracemalloc.start()
    out = _as_float32(view)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out.dtype == np.float32 and out.flags.c_contiguous and out.shape == (100000, 30)
    assert peak <= out.nbytes * 1.05  # one float32 array only
    f32 = np.ascontiguousarray(out)
    assert np.shares_memory(_as_float32(f32), f32)  # already float32 contiguous: no copy
    assert np.array_equal(out, view.astype(np.float32))


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_dense_binary_consensus_like_matrix(variant):
    rs = np.random.RandomState(0)
    lab = rs.randint(0, 4, size=3000)
    M = np.zeros((3000, 24))
    for j in range(6):
        perm = rs.permutation(4)
        M[np.arange(3000), perm[lab] + 4 * j] = 1.0
    log = CallLog()
    km = make_kmeans_class(MiniBatchKMeans, variant, log)(
        n_clusters=4, batch_size=100, random_state=0).fit(M)
    assert adjusted_rand_score(lab, km.labels_) > 0.95
    assert log.records[0].d == 24


@pytest.mark.parametrize("variant", EMEANS_VARIANTS)
def test_sparse_and_dataframe_inputs(variant):
    X, _ = make_blobs(2000, 6, centers=3, random_state=0)
    cls = make_kmeans_class(KMeans, variant, CallLog())
    a = cls(n_clusters=3, random_state=0, n_init=10).fit(sp.csr_matrix(X)).labels_
    b = cls(n_clusters=3, random_state=0, n_init=10).fit(pd.DataFrame(X)).labels_
    c = cls(n_clusters=3, random_state=0, n_init=10).fit(X).labels_
    assert np.array_equal(a, c) and np.array_equal(b, c)


def test_sklearn_variant_sparse_and_dataframe_logged():
    X, _ = make_blobs(500, 3, centers=3, random_state=0)
    log = CallLog()
    cls = make_kmeans_class(KMeans, "sklearn", log)
    cls(n_clusters=3, random_state=0, n_init=2).fit(sp.csr_matrix(X))
    cls(n_clusters=3, random_state=0, n_init=2).fit(pd.DataFrame(X))
    assert len(log.records) == 2 and log.records[0].inertia == pytest.approx(log.records[1].inertia)


def test_get_set_params():
    cls = make_kmeans_class(MiniBatchKMeans, "emeans-cpu", CallLog())
    km = cls(n_clusters=6, batch_size=100, random_state=3)
    assert km.get_params() == {"n_clusters": 6, "batch_size": 100, "random_state": 3}
    assert km.set_params(n_clusters=7) is km and km.get_params()["n_clusters"] == 7
    X, _ = make_blobs(1000, 3, centers=7, random_state=0)
    assert km.fit(X).cluster_centers_.shape == (7, 3)


def test_n_clusters_default_matches_original():
    cls = make_kmeans_class(KMeans, "emeans-cpu", CallLog())
    assert cls().get_params() == {}
    X, _ = make_blobs(500, 3, centers=8, random_state=0)
    assert cls(random_state=0).fit(X).cluster_centers_.shape[0] == 8


def pipeline_like_function(cls, X):
    return cls(n_clusters=3, random_state=0).fit(X)


def pipeline_like_fit_predict(cls, X):
    return cls(n_clusters=3, random_state=0).fit_predict(X)


@pytest.mark.parametrize("variant", ["sklearn"] + EMEANS_VARIANTS)
def test_site_is_pipeline_function(variant):
    X, _ = make_blobs(500, 3, centers=3, random_state=0)
    log = CallLog()
    cls = make_kmeans_class(KMeans, variant, log)
    pipeline_like_function(cls, X)
    pipeline_like_fit_predict(cls, X)
    assert [r.site.split(":")[1] for r in log.records] == ["pipeline_like_function", "pipeline_like_fit_predict"]
    assert all(r.site.endswith(("pipeline_like_function", "pipeline_like_fit_predict")) for r in log.records)
    assert all(not r.site.startswith(("emeans_bench.wrapper", "sklearn")) for r in log.records)


@needs_cuda
@pytest.mark.parametrize("variant", GPU_VARIANTS)
def test_gpu_memory_released_after_fit(variant):
    import torch
    X = np.random.RandomState(0).rand(200000, 16).astype(np.float32)
    cls = make_kmeans_class(MiniBatchKMeans, variant, CallLog())
    cls(n_clusters=8, random_state=0).fit(X)  # warm up (triton compile, context)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for i in range(3):
        km = cls(n_clusters=8, random_state=i).fit(X)
        km.predict(X[:1000])
    after = torch.cuda.memory_allocated()
    assert after - before < 4 * 2**20, f"VRAM grew {(after - before) / 2**20:.1f} MiB"


@needs_cuda
def test_gpu_logs_have_distinct_variants_and_positive_time():
    X, _ = make_blobs(5000, 8, centers=4, random_state=0)
    log = CallLog()
    for v in GPU_VARIANTS:
        make_kmeans_class(MiniBatchKMeans, v, log)(n_clusters=4, random_state=0).fit(X)
    assert [r.variant for r in log.records] == GPU_VARIANTS
    assert all(r.seconds > 0 for r in log.records)


@needs_cuda
@pytest.mark.parametrize("variant,rep", [("emeans-gpu-fp32", "float32"), ("emeans-gpu-bf16", "bfloat16")])
def test_gpu_representation(variant, rep):
    X, _ = make_blobs(5000, 8, centers=4, random_state=0)
    km = make_kmeans_class(MiniBatchKMeans, variant, CallLog())(n_clusters=4, random_state=0).fit(X)
    assert km.recipe_["representation"] == rep


@needs_cuda
def test_gpu_fp32_and_bf16_differ():
    X, _ = make_blobs(50000, 64, centers=20, cluster_std=3.0, random_state=0)
    inert = {}
    for v in ("emeans-gpu-fp32", "emeans-gpu-bf16"):
        inert[v] = make_kmeans_class(MiniBatchKMeans, v, CallLog())(n_clusters=20, random_state=0).fit(X).inertia_
    assert inert["emeans-gpu-fp32"] != inert["emeans-gpu-bf16"]


def test_representation_guard_raises(monkeypatch):
    pytest.importorskip("torch")
    if not HAS_CUDA:
        pytest.skip("cuda")
    import faiss.contrib.e_means as fe
    monkeypatch.setattr(fe, "QuantizedEmeans", lambda d, k, seed, quantizer: fe.Emeans(d, k, seed=seed))  # fp32 variant would silently run bf16
    X, _ = make_blobs(3000, 8, centers=3, random_state=0)
    with pytest.raises(RuntimeError, match="expected 'float32'"):
        make_kmeans_class(MiniBatchKMeans, "emeans-gpu-fp32", CallLog())(n_clusters=3, random_state=0).fit(X)


def test_sklearn_variant_weighted_fit_flagged_fallback():
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, "sklearn", log)
    X = np.random.RandomState(0).rand(300, 3)
    cls(n_clusters=3, random_state=0).fit(X)
    cls(n_clusters=3, random_state=0).fit(X, sample_weight=np.ones(300))
    assert [r.fallback for r in log.records] == [False, True]


@pytest.mark.parametrize("variant", ["sklearn", "emeans-cpu"])
def test_log_inertia_cost_is_recorded_apart_from_kmeans_seconds(monkeypatch, variant):
    import time

    import emeans_bench.wrapper as wrapper

    real = wrapper._inertia

    def slow(*args):
        time.sleep(0.3)
        return real(*args)

    monkeypatch.setattr(wrapper, "_inertia", slow)
    log = CallLog()
    cls = make_kmeans_class(MiniBatchKMeans, variant, log)
    X = np.random.RandomState(0).rand(300, 3)
    cls(n_clusters=3, random_state=0).fit(X)
    cls(n_clusters=3, random_state=0).fit(X, sample_weight=np.ones(300))
    assert all(r.logging_seconds >= 0.3 for r in log.records)
    assert all(r.seconds < 0.3 for r in log.records)

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

pytest.importorskip("sc3s")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines" / "hlca_sc3s"))
import run  # noqa: E402


def _adata(n=4000, seed=0):
    X, y = make_blobs(n_samples=n, n_features=30, centers=6, cluster_std=1.0, random_state=seed)
    a = ad.AnnData(X=np.zeros((n, 1), dtype="float32"),
                   obs=pd.DataFrame({"truth": y}, index=[str(i) for i in range(n)]))
    a.obsm["X_pca"] = X.astype("float32")
    return a, y


SEEDS = range(10)


def _seed_aris(variant):
    out = {}
    for seed in SEEDS:
        a, y = _adata()
        labels, log = run.main_inner(a, variant, seed, ks=[4, 6])
        assert {"sc3s_4", "sc3s_6"} <= set(a.obs.columns)
        assert list(labels.columns) == ["sc3s_4", "sc3s_6"]
        if variant != "sklearn":
            assert any(not r.fallback for r in log.records)
            assert any(r.fallback for r in log.records)
        out[seed] = adjusted_rand_score(y, a.obs["sc3s_6"])
    print(f"\nARI k=6 {variant}: " + " ".join(f"{s}:{v:.3f}" for s, v in out.items()))
    return out


def test_sklearn_recovers_groups_on_every_seed():
    aris = _seed_aris("sklearn")
    assert all(v > 0.8 for v in aris.values()), aris


def test_emeans_recovers_groups_on_median_seed():
    # Median, not every seed: this is e-means behaviour, not a wrapper bug. e-means starts from random
    # rows, and SC3s's binary consensus matrix has only a handful of distinct rows, so starting
    # centroids are often duplicates and two groups can stay merged (seeds 0 and 4 fall below 0.8).
    # sklearn's k-means++ avoids that. test_emeans_consensus_labels_match_direct_numpyemeans is the
    # wrapper check.
    aris = _seed_aris("emeans-cpu")
    assert np.median(list(aris.values())) > 0.8, aris


@pytest.mark.parametrize("seed", [0, 1])  # one seed with merged groups, one without
def test_emeans_consensus_labels_match_direct_numpyemeans(monkeypatch, seed):
    from faiss.contrib.e_means import NumpyEmeans
    import emeans_bench.patch as patch

    captured = []
    make = patch.make_kmeans_class

    def spying(original, variant, log):
        cls = make(original, variant, log)

        class Spy(cls):
            def fit(self, X, y=None, sample_weight=None):
                super().fit(X, y, sample_weight=sample_weight)
                if sample_weight is None and self.n_clusters == 6:  # SC3s's consensus-matrix call
                    captured.append((np.array(X), self.labels_.copy(), log.records[-1]))
                return self

        return Spy

    monkeypatch.setattr(patch, "make_kmeans_class", spying)
    a, _ = _adata()
    run.main_inner(a, "emeans-cpu", seed, ks=[4, 6])

    assert len(captured) == 1
    X, labels, rec = captured[0]
    assert set(np.unique(X)) == {0, 1}
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    em = NumpyEmeans(Xf.shape[1], 6, seed=rec.seed)
    em.train(Xf)
    _, direct = em.assign(Xf)
    np.testing.assert_array_equal(labels, np.asarray(direct))
    np.testing.assert_array_equal(a.obs["sc3s_6"].astype(int).to_numpy(), np.asarray(direct))


@pytest.mark.parametrize("variant", ["sklearn", "emeans-cpu"])
def test_cpu_path_does_not_import_torch(variant):
    import subprocess
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import run, test_hlca_sc3s_smoke as t\n"
        "a, _ = t._adata(1500)\n"
        "run.main_inner(a, %r, 0, ks=[4, 6])\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    ) % (str(Path(run.__file__).parent), variant)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(Path(__file__).parent), env={**__import__("os").environ,
                       "PYTHONPATH": str(Path(__file__).parent)})
    assert r.returncode == 0, r.stderr[-800:]

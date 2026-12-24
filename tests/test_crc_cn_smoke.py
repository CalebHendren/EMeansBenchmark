import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

sm = pytest.importorskip("scimap")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines" / "crc_cn"))
import run  # noqa: E402


def _adata(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {
            "X_centroid": rng.uniform(0, 1000, n),
            "Y_centroid": rng.uniform(0, 1000, n),
            "ClusterName": rng.choice([f"type{i}" for i in range(6)], n),
            "imageid": rng.choice(["a", "b"], n),
        },
        index=[str(i) for i in range(n)],
    )
    a = ad.AnnData(X=rng.random((n, 5)).astype("float32"), obs=obs)
    return sm.tl.spatial_count(
        a, x_coordinate="X_centroid", y_coordinate="Y_centroid", phenotype="ClusterName",
        method="knn", knn=10, imageid="imageid", verbose=False,
    )


@pytest.mark.parametrize("variant", ["sklearn", "emeans-cpu"])
def test_main_inner(variant):
    a = _adata()
    shape = a.uns["spatial_count"].shape
    labels, log = run.main_inner(a, variant, 0)
    assert len(labels) == a.n_obs
    assert len(set(labels)) <= 10
    assert len(log.records) == 1
    assert log.records[0].k == 10
    assert a.uns["spatial_count"].shape == shape


@pytest.mark.parametrize("variant", ["sklearn", "emeans-cpu"])
def test_cpu_path_does_not_import_torch(variant):
    import subprocess
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import run, test_crc_cn_smoke as t\n"
        "run.main_inner(t._adata(1000), %r, 0)\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    ) % (str(Path(run.__file__).parent), variant)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(Path(__file__).parent), env={**__import__("os").environ,
                       "PYTHONPATH": str(Path(__file__).parent)})
    assert r.returncode == 0, r.stderr[-800:]

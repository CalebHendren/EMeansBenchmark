"""End-to-end run.py CLI on tiny synthetic data: --threads and the run JSON's thread/logging fields.

run.py is copied into a temporary tree, so it reads and writes there and never touches data/ or results/.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _script(tmp_path, pipeline):
    dest = tmp_path / "pipelines" / pipeline
    dest.mkdir(parents=True)
    shutil.copy(REPO / "pipelines" / pipeline / "run.py", dest / "run.py")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    return dest / "run.py"


def _hlca(tmp_path):
    pytest.importorskip("sc3s")
    rng = np.random.default_rng(0)
    a = ad.AnnData(X=np.zeros((600, 1), dtype="float32"),
                   obs=pd.DataFrame(index=[str(i) for i in range(600)]))
    a.obsm["X_pca"] = rng.normal(size=(600, 10)).astype("float32")
    script = _script(tmp_path, "hlca_sc3s")
    a.write_h5ad(tmp_path / "data" / "processed" / "hlca_pca.h5ad")
    (tmp_path / "results" / "hlca_k.json").write_text('{"k_level2": 3, "k_level3": 5}')
    (tmp_path / "results" / "prep_hlca.json").write_text('{"subsampled": false}')
    return script, tmp_path / "results" / "raw" / "hlca"


def _crc(tmp_path):
    sm = pytest.importorskip("scimap")
    rng = np.random.default_rng(0)
    n = 600
    obs = pd.DataFrame({"X_centroid": rng.uniform(0, 1000, n), "Y_centroid": rng.uniform(0, 1000, n),
                        "ClusterName": rng.choice([f"type{i}" for i in range(6)], n),
                        "imageid": rng.choice(["a", "b"], n)}, index=[str(i) for i in range(n)])
    a = sm.tl.spatial_count(ad.AnnData(X=rng.random((n, 5)).astype("float32"), obs=obs),
                            x_coordinate="X_centroid", y_coordinate="Y_centroid", phenotype="ClusterName",
                            method="knn", knn=10, imageid="imageid", verbose=False)
    script = _script(tmp_path, "crc_cn")
    a.write_h5ad(tmp_path / "data" / "processed" / "crc_cn.h5ad")
    return script, tmp_path / "results" / "raw" / "crc"


def _run(script, *args):
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
    r = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True,
                       timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-1500:]


@pytest.mark.parametrize("build", [_hlca, _crc], ids=["hlca", "crc"])
@pytest.mark.parametrize("variant", ["sklearn", "emeans-cpu"])
def test_threads_and_logging_fields(tmp_path, build, variant):
    script, out = build(tmp_path)
    _run(script, "--variant", variant, "--seed", "0")
    default = json.loads((out / f"{variant}_s0_run.json").read_text())
    _run(script, "--variant", variant, "--seed", "0", "--threads", "3")
    limited = json.loads((out / f"{variant}_s0_t3_run.json").read_text())
    assert (out / f"{variant}_s0_t3_calls.csv").exists()
    assert (out / f"{variant}_s0_t3_labels.parquet").exists()
    assert json.loads((out / f"{variant}_s0_run.json").read_text()) == default  # not overwritten

    assert default["threads_requested"] is None
    assert limited["threads_requested"] == 3
    for row in (default, limited):
        assert row["threadpools"]
        assert all(set(p) == {"user_api", "internal_api", "prefix", "num_threads"} for p in row["threadpools"])
        assert any(p["user_api"] == "openmp" for p in row["threadpools"])
    assert {p["num_threads"] for p in limited["threadpools"]} == {3}
    if os.cpu_count() > 3:
        assert max(p["num_threads"] for p in default["threadpools"]) > 3
    if variant == "emeans-cpu":
        assert limited["faiss_threads"] == 3
    else:
        assert limited["faiss_threads"] is None

    calls = pd.read_csv(out / f"{variant}_s0_t3_calls.csv")
    assert (calls["logging_seconds"] > 0).all()
    assert limited["logging_seconds"] == pytest.approx(calls["logging_seconds"].sum())
    assert limited["step_seconds_net"] == pytest.approx(limited["step_seconds"] - limited["logging_seconds"])


@pytest.mark.parametrize("build", [_hlca, _crc], ids=["hlca", "crc"])
def test_warmup_run_with_threads_has_both_suffixes(tmp_path, build):
    script, out = build(tmp_path)
    _run(script, "--variant", "sklearn", "--seed", "0", "--threads=2", "--warmup")
    row = json.loads((out / "sklearn_s0_t2_run_warmup.json").read_text())
    assert row["threads_requested"] == 2 and row["warmup"] is True

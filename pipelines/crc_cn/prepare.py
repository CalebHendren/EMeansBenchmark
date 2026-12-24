"""Build data/processed/crc_cn.h5ad from the Schurch CRC CODEX table and run scimap spatial_count.

Everything up to spatial_count is preprocessing and is not timed in the benchmark.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "crc" / "CRC_clusters_neighborhoods_markers.csv"
OUT = ROOT / "data" / "processed" / "crc_cn.h5ad"
PREP_JSON = ROOT / "results" / "prep_crc.json"
URL = ("https://data.mendeley.com/public-files/datasets/mpjzbtfgfr/files/"
       "c24351b3-76d7-444f-9edf-0246356b0c78/file_downloaded")
SHA256 = "416cc3926a7a900ce3b22a33be699535ca35ae85fca4585a8ba5dad6d7f3c677"
UA = "Mozilla/5.0 (X11; Linux x86_64)"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw() -> None:
    if RAW.exists() and sha256_of(RAW) == SHA256:
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-A", UA, "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(RAW), URL], check=True)
    got = sha256_of(RAW)
    if got != SHA256:
        raise RuntimeError(f"sha256 mismatch for {RAW}: {got}")


def main() -> None:
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scimap as sm

    ensure_raw()
    t_start = time.perf_counter()
    df = pd.read_csv(RAW, index_col=0)
    df.index = df.index.astype(str)  # unique string row ids; scimap reindexes by obs_names
    marker_cols = [c for c in df.columns if " - " in c]
    X = df[marker_cols].to_numpy(dtype="float32")
    obs = df.drop(columns=marker_cols).copy()
    obs["X_centroid"] = obs["X:X"].astype("float64")
    obs["Y_centroid"] = obs["Y:Y"].astype("float64")
    obs["imageid"] = obs["File Name"].astype(str)
    obs["ClusterName"] = obs["ClusterName"].astype(str)
    obs = obs.rename(columns=str)
    # h5ad cannot store mixed-type object columns; stringify remaining object columns
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str)
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=marker_cols))

    per_img = adata.obs.groupby("imageid")[["X_centroid", "Y_centroid"]].agg(["min", "max"])
    spots_per_file = adata.obs.groupby("imageid")["spots"].nunique().max()
    files_per_spot = adata.obs.groupby("spots")["imageid"].nunique().max()

    t0 = time.perf_counter()
    sm.tl.spatial_count(adata, x_coordinate="X_centroid", y_coordinate="Y_centroid", phenotype="ClusterName",
                        method="knn", knn=10, imageid="imageid", verbose=False)
    spatial_count_seconds = time.perf_counter() - t0
    # h5ad keys cannot contain "/" (e.g. "immune cells / vasculature"); rename columns only, values untouched
    renamed = {c: c.replace("/", "|") for c in adata.uns["spatial_count"].columns if "/" in c}
    adata.uns["spatial_count"] = adata.uns["spatial_count"].rename(columns=renamed)
    sc = adata.uns["spatial_count"]
    assert sc.shape == (adata.n_obs, adata.obs["ClusterName"].nunique()), sc.shape
    assert adata.obs["neighborhood10"].notna().all() and "spots" in adata.obs

    OUT.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(OUT)
    total = time.perf_counter() - t_start

    PREP_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREP_JSON.write_text(json.dumps({
        "pipeline": "crc_cn",
        "source_url": URL,
        "sha256": SHA256,
        "n_cells": int(adata.n_obs),
        "n_markers": len(marker_cols),
        "marker_columns": marker_cols,
        "obs_columns": list(map(str, adata.obs.columns)),
        "mapping": {"X_centroid": "X:X", "Y_centroid": "Y:Y", "imageid": "File Name",
                    "phenotype": "ClusterName", "X": "columns containing ' - ' (antibody markers)",
                    "reference_labels": "neighborhood10"},
        "n_images": int(adata.obs["imageid"].nunique()),
        "n_phenotypes": int(adata.obs["ClusterName"].nunique()),
        "spatial_count_renamed_columns": renamed,
        "spatial_count_shape": list(sc.shape),
        "spatial_count_params": {"method": "knn", "knn": 10, "phenotype": "ClusterName", "imageid": "imageid"},
        "coord_check": {
            "coords_per_image": True,
            "x_min_range": [float(per_img[("X_centroid", "min")].min()), float(per_img[("X_centroid", "min")].max())],
            "x_max_range": [float(per_img[("X_centroid", "max")].min()), float(per_img[("X_centroid", "max")].max())],
            "y_min_range": [float(per_img[("Y_centroid", "min")].min()), float(per_img[("Y_centroid", "min")].max())],
            "y_max_range": [float(per_img[("Y_centroid", "max")].min()), float(per_img[("Y_centroid", "max")].max())],
            "note": "every File Name spans roughly 0-1900 x 0-1440, so X:X/Y:Y restart per region; imageid must be File Name",
            "max_spots_per_file": int(spots_per_file),
            "max_files_per_spot": int(files_per_spot),
        },
        "spatial_count_seconds": spatial_count_seconds,
        "prep_seconds": total,
    }, indent=2))
    print(f"wrote {OUT} ({adata.n_obs} cells, spatial_count {sc.shape}) in {total:.1f}s")


if __name__ == "__main__":
    main()

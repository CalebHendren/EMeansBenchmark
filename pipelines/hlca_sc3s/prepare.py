"""Build data/processed/hlca_pca.h5ad from the HLCA core h5ad for SC3s.

Preprocessing follows the SC3s README workflow (filter_genes min_cells=10 -> log1p -> pca arpack), plus
normalize_total and highly_variable_genes from the Scanpy tutorial the README points to, so PCA is run on
HVGs only (memory). Only raw/X, obs and raw/var are read; the normalized X is never loaded.
Memory handling: the raw CSR (1.14e9 nonzeros) is loaded once with int32 indices (~9 GiB); filter_genes
is done by counting cells per gene and zeroing removed genes in place (scanpy's filter_genes would copy the
matrix); normalize_total and log1p run in place via scanpy; highly_variable_genes runs scanpy's own code
on gene-level mean/variance of expm1(X) streamed in row blocks (scanpy's seurat flavour would otherwise
copy the whole matrix twice). Not timed in the benchmark.
"""
from __future__ import annotations

import gc
import json
import resource
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "hlca" / "688185ad-11c2-4172-a53a-f4f1f4076860.h5ad"
RAW_BYTES = 5_873_612_847
OUT = ROOT / "data" / "processed" / "hlca_pca.h5ad"
PREP_JSON = ROOT / "results" / "prep_hlca.json"
K_JSON = ROOT / "results" / "hlca_k.json"
URL = "https://datasets.cellxgene.cziscience.com/688185ad-11c2-4172-a53a-f4f1f4076860.h5ad"
SUBSAMPLE_N = 300_000
SUBSAMPLE_SEED = 0
AS_LIMIT_GIB = 22
BLOCK_ROWS = 20_000
OBS_KEEP = ["ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4", "ann_level_5", "ann_finest_level",
            "donor_id", "dataset", "study", "sample", "tissue", "disease", "sex", "assay"]
MISSING = {"None", "Unknown", "nan", "NaN", ""}


def ensure_raw() -> None:
    if RAW.exists() and RAW.stat().st_size == RAW_BYTES:
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(RAW), URL], check=True)
    if RAW.stat().st_size != RAW_BYTES:
        raise RuntimeError(f"unexpected size for {RAW}: {RAW.stat().st_size}")


def distinct_labels(series) -> int:
    s = series.astype(object)
    return int(len({str(v) for v in s if v is not None and str(v) not in MISSING}))


def stratified_rows(labels, n_target: int, seed: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).astype(str)
    n = len(labels)
    frac = n_target / n
    picks = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        m = max(1, int(round(len(idx) * frac)))
        picks.append(rng.choice(idx, size=min(m, len(idx)), replace=False))
    return np.sort(np.concatenate(picks))


def read_raw_csr(f, rows=None, block_rows: int = BLOCK_ROWS):
    """Read raw/X as float32 CSR with int32 indices; `rows` (sorted) selects a subset of rows."""
    import numpy as np
    import scipy.sparse as sp

    g = f["raw/X"]
    n_obs, n_var = (int(v) for v in g.attrs["shape"])
    indptr = g["indptr"][:]
    if rows is None:
        nnz = int(indptr[-1])
        data = np.empty(nnz, dtype=np.float32)
        indices = np.empty(nnz, dtype=np.int32)
        for r0 in range(0, n_obs, block_rows):
            r1 = min(r0 + block_rows, n_obs)
            s, e = int(indptr[r0]), int(indptr[r1])
            data[s:e] = g["data"][s:e]
            indices[s:e] = g["indices"][s:e]
        return sp.csr_matrix((data, indices, indptr), shape=(n_obs, n_var), copy=False)
    blocks = []
    rows = np.asarray(rows)
    for r0 in range(0, n_obs, block_rows):
        r1 = min(r0 + block_rows, n_obs)
        sel = rows[(rows >= r0) & (rows < r1)] - r0
        if not len(sel):
            continue
        s, e = int(indptr[r0]), int(indptr[r1])
        m = sp.csr_matrix((g["data"][s:e].astype(np.float32), g["indices"][s:e].astype(np.int32),
                           indptr[r0:r1 + 1] - s), shape=(r1 - r0, n_var))
        blocks.append(m[sel])
    return sp.vstack(blocks, format="csr", dtype=np.float32)


def gene_stats_expm1(X, keep, block_rows: int = BLOCK_ROWS):
    """Per-gene mean and (ddof=1) variance of expm1(X), streamed in row blocks (matches scanpy's _get_mean_var)."""
    import numpy as np
    n, g = X.shape
    s1 = np.zeros(g)
    s2 = np.zeros(g)
    for r0 in range(0, n, block_rows):
        blk = X[r0:r0 + block_rows]
        v = np.expm1(blk.data.astype(np.float64))
        s1 += np.bincount(blk.indices, weights=v, minlength=g)
        s2 += np.bincount(blk.indices, weights=v * v, minlength=g)
    mean = s1 / n
    var = (s2 / n - mean ** 2) * n / (n - 1)
    return mean[keep], var[keep]


def hvg_mask(X, keep):
    """scanpy.pp.highly_variable_genes (defaults, flavor='seurat') on the kept genes; returns bool mask over all genes."""
    import anndata as ad
    import numpy as np
    import scanpy as sc
    import scanpy.preprocessing._highly_variable_genes as hv

    mean, var = gene_stats_expm1(X, keep)
    stub = ad.AnnData(X=np.zeros((2, int(keep.sum())), dtype=np.float32))
    stub.uns["log1p"] = {"base": None}
    orig = hv._get_mean_var
    hv._get_mean_var = lambda x, *a, **k: (mean.copy(), var.copy())
    try:
        sc.pp.highly_variable_genes(stub)
    finally:
        hv._get_mean_var = orig
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[np.flatnonzero(keep)[stub.var["highly_variable"].to_numpy()]] = True
    return mask


def main() -> None:
    import anndata as ad
    import h5py
    import numpy as np
    import scanpy as sc
    import scipy.sparse as sp
    from emeans_bench.resources import RssSampler, peak_rss_mb

    ensure_raw()
    resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT_GIB << 30, resource.RLIM_INFINITY))
    steps: dict[str, float] = {}
    subsampled = False
    fallback_reason = None
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    with h5py.File(RAW, "r") as f:
        try:
            read_elem = ad.io.read_elem
        except AttributeError:
            read_elem = ad.experimental.read_elem
        obs = read_elem(f["obs"])
        var_names = np.asarray(f["raw/var/_index"][:]).astype(str)
        n_obs_full = len(obs)
        steps["read_obs_var"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        try:
            X = read_raw_csr(f)
        except MemoryError:
            subsampled, fallback_reason = True, "MemoryError reading full raw/X"
            gc.collect()
            rows = stratified_rows(obs["ann_level_3"].astype(str), SUBSAMPLE_N, SUBSAMPLE_SEED)
            X = read_raw_csr(f, rows)
            obs = obs.iloc[rows]
        steps["read_raw_x"] = time.perf_counter() - t0
    n_genes_raw = X.shape[1]
    n_nnz_raw = int(X.nnz)

    def run_prep(X, obs):
        s = {}
        # filter_genes(min_cells=10): count cells per gene, zero removed genes in place
        t0 = time.perf_counter()
        counts = np.zeros(X.shape[1], dtype=np.int64)
        for a in range(0, X.nnz, 1 << 27):
            counts += np.bincount(X.indices[a:a + (1 << 27)], minlength=X.shape[1])
        keep = counts >= 10
        for a in range(0, X.nnz, 1 << 27):
            sl = slice(a, a + (1 << 27))
            X.data[sl][~keep[X.indices[sl]]] = 0
        s["filter_genes"] = time.perf_counter() - t0
        adata = ad.AnnData(X=X, obs=obs[[]].copy(), var=None)
        # normalize_total (scanpy defaults except as noted), then log1p, both in place
        t0 = time.perf_counter()
        sc.pp.normalize_total(adata, target_sum=1e4)
        s["normalize_total"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sc.pp.log1p(adata)
        s["log1p"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        mask = hvg_mask(adata.X, keep)
        s["highly_variable_genes"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        Xc = adata.X
        cols = np.flatnonzero(mask)
        blocks = [Xc[r0:r0 + BLOCK_ROWS][:, cols] for r0 in range(0, Xc.shape[0], BLOCK_ROWS)]
        del adata, Xc
        gc.collect()
        small = sp.vstack(blocks, format="csr", dtype=np.float32)
        del blocks
        s["subset_hvg"] = time.perf_counter() - t0
        return small, keep, mask, s

    with RssSampler() as rss_prep:
        try:
            small, keep, mask, s = run_prep(X, obs)
        except MemoryError:
            if subsampled:
                raise
            subsampled, fallback_reason = True, "MemoryError during preprocessing"
            del X
            gc.collect()
            rows = stratified_rows(obs["ann_level_3"].astype(str), SUBSAMPLE_N, SUBSAMPLE_SEED)
            with h5py.File(RAW, "r") as f:
                X = read_raw_csr(f, rows)
            obs = obs.iloc[rows]
            small, keep, mask, s = run_prep(X, obs)
    steps.update(s)
    del X
    gc.collect()

    t0 = time.perf_counter()
    pa = ad.AnnData(X=small, obs=obs[[]].copy())
    sc.tl.pca(pa, svd_solver="arpack")
    steps["pca"] = time.perf_counter() - t0
    X_pca = np.asarray(pa.obsm["X_pca"], dtype=np.float32)
    n_comps = int(X_pca.shape[1])
    n_hvg = int(mask.sum())
    del pa, small
    gc.collect()

    keep_cols = [c for c in OBS_KEEP if c in obs.columns]
    out_obs = obs[keep_cols].copy()
    for c in out_obs.columns:
        out_obs[c] = out_obs[c].astype(str).astype("category")
    out = ad.AnnData(obs=out_obs)
    out.obsm["X_pca"] = X_pca
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(OUT)

    ks = {"k_level2": distinct_labels(out_obs["ann_level_2"]), "k_level3": distinct_labels(out_obs["ann_level_3"])}
    K_JSON.write_text(json.dumps(ks, indent=2))
    PREP_JSON.write_text(json.dumps({
        "pipeline": "hlca_sc3s",
        "source_url": URL, "raw_bytes": RAW_BYTES,
        "n_cells_full": int(n_obs_full), "n_cells": int(out.n_obs),
        "subsampled": subsampled, "fallback_reason": fallback_reason,
        "subsample": {"n_target": SUBSAMPLE_N, "stratify": "ann_level_3", "seed": SUBSAMPLE_SEED} if subsampled else None,
        "n_genes_raw": int(n_genes_raw), "n_nonzeros_raw": n_nnz_raw,
        "n_genes_after_filter": int(keep.sum()), "n_hvg": n_hvg, "n_pcs": n_comps,
        "matrix_read": "raw/X (counts, CSR float32); normalized X never loaded",
        "sc3s_readme_workflow": ["sc.pp.filter_genes(adata, min_cells=10)", "sc.pp.log1p(adata)",
                                 "sc.tl.pca(adata, svd_solver='arpack')"],
        "steps_and_params": [
            {"step": "filter_genes", "params": {"min_cells": 10}, "source": "SC3s README",
             "note": "cell counts per gene via bincount; removed genes zeroed in place (equivalent, avoids a matrix copy)"},
            {"step": "normalize_total", "params": {"target_sum": 1e4}, "source": "Scanpy pbmc3k tutorial linked from SC3s README",
             "note": "README minimal workflow has no normalization; raw counts would make PCA depth-driven"},
            {"step": "log1p", "params": {}, "source": "SC3s README"},
            {"step": "highly_variable_genes", "params": {"scanpy defaults": "flavor='seurat', min_mean=0.0125, max_mean=3, min_disp=0.5, n_top_genes=None"},
             "source": "Scanpy pbmc3k tutorial; SC3s docs do not specify",
             "note": "scanpy's own function, fed gene mean/variance of expm1(X) streamed in row blocks (avoids two full matrix copies)"},
            {"step": "subset to HVGs", "params": {}},
            {"step": "pca", "params": {"svd_solver": "arpack", "n_comps": "scanpy default (50)", "zero_center": True},
             "source": "SC3s README (svd_solver); n_comps scanpy default; no scale step (README has none)"},
        ],
        "obs_columns_kept": keep_cols,
        "k_excludes": sorted(MISSING),
        "steps_seconds": steps,
        "total_seconds": time.perf_counter() - t_all,
        "process_peak_rss_mb": peak_rss_mb(),
        "prep_step_peak_rss_mb": rss_prep.peak_mb,
        "rlimit_as_gib": AS_LIMIT_GIB,
        **ks,
    }, indent=2))
    print(f"wrote {OUT}: {out.n_obs} cells, {n_hvg} HVGs, {n_comps} PCs, subsampled={subsampled}, ks={ks}")


if __name__ == "__main__":
    main()

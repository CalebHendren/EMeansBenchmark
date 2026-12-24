"""Run sc3s.tl.consensus on the prepared HLCA PCA data with a chosen k-means variant."""
from __future__ import annotations

import os
import sys


def _apply_threads(argv) -> None:
    """Set the BLAS/OpenMP thread variables from --threads, before numpy, sklearn, faiss or torch load."""
    import argparse

    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--threads", type=int)
    n = p.parse_known_args(argv)[0].threads
    if n is not None:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(n)


if __name__ == "__main__":
    _apply_threads(sys.argv[1:])

import argparse
import json
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

ROOT = Path(__file__).resolve().parents[2]
H5AD = ROOT / "data" / "processed" / "hlca_pca.h5ad"
PREP_JSON = ROOT / "results" / "prep_hlca.json"
K_JSON = ROOT / "results" / "hlca_k.json"
OUT_DIR = ROOT / "results" / "raw" / "hlca"
WARMUP_ROWS = 10_000
WARMUP_SEED = 12345


def _consensus(adata, variant: str, seed: int, ks, log):
    import sc3s
    from emeans_bench.patch import SC3S_TARGETS, patched
    from emeans_bench.resources import Timer

    sync = variant.startswith("emeans-gpu")
    with patched(SC3S_TARGETS, variant, log):
        with Timer(sync_cuda=sync) as t:
            sc3s.tl.consensus(adata, n_clusters=list(ks), random_state=seed)
    return t.seconds


def _label_frame(adata, ks):
    import pandas as pd

    cols = [f"sc3s_{k}" for k in ks]
    return pd.DataFrame({c: adata.obs[c].astype(int).to_numpy() for c in cols}, index=adata.obs_names.copy())


def main_inner(adata, variant: str, seed: int, ks):
    """Run SC3s consensus on one AnnData; return (labels DataFrame, CallLog)."""
    from emeans_bench.calllog import CallLog

    log = CallLog()
    _consensus(adata, variant, seed, ks, log)
    return _label_frame(adata, ks), log


def main(argv=None) -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--variant", required=True,
                   choices=["sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--threads", type=int, help="BLAS/OpenMP threads (default: library default)")
    args = p.parse_args(argv)
    if args.threads is not None and args.threads < 1:
        p.error("--threads must be at least 1")
    _apply_threads(sys.argv[1:] if argv is None else argv)  # for callers of main(argv)
    variant, seed = args.variant, args.seed
    gpu = variant.startswith("emeans-gpu")

    import anndata as ad
    import numpy as np
    from emeans_bench.calllog import CallLog
    from emeans_bench.resources import RssSampler, cuda_peak_mb, peak_rss_mb, reset_cuda_peak, threadpools

    kj = json.loads(K_JSON.read_text())
    ks = [int(kj["k_level2"]), int(kj["k_level3"])]
    subsampled = bool(json.loads(PREP_JSON.read_text())["subsampled"])
    adata = ad.read_h5ad(H5AD)

    cuda_init_seconds = None
    if gpu:
        import torch
        t0 = time.perf_counter()
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        cuda_init_seconds = time.perf_counter() - t0

    # Untimed in-process warm-up of the whole consensus step on a small subsample (all variants).
    rng = np.random.default_rng(WARMUP_SEED)
    idx = np.sort(rng.choice(adata.n_obs, size=min(WARMUP_ROWS, adata.n_obs), replace=False))
    sub = ad.AnnData(X=np.zeros((len(idx), 1), dtype="float32"), obs=adata.obs.iloc[idx][[]].copy())
    sub.obsm["X_pca"] = np.asarray(adata.obsm["X_pca"])[idx]
    t0 = time.perf_counter()
    _consensus(sub, variant, seed, ks, CallLog())
    warmup_seconds = time.perf_counter() - t0
    del sub
    pools = threadpools()  # after the warm-up, so every library the step uses is loaded
    faiss_threads = None
    if variant == "emeans-cpu":
        import faiss
        faiss_threads = faiss.omp_get_max_threads()
    if gpu:
        reset_cuda_peak()

    log = CallLog()
    with RssSampler() as rss:
        step_seconds = _consensus(adata, variant, seed, ks, log)
    labels = _label_frame(adata, ks)

    suffix = "_warmup" if args.warmup else ""
    stem = f"{variant}_s{seed}" + ("" if args.threads is None else f"_t{args.threads}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(OUT_DIR / f"{stem}_labels{suffix}.parquet")
    log.write(OUT_DIR / f"{stem}_calls{suffix}.csv")
    backends = sorted({r.backend for r in log.records})
    row = {
        "pipeline": "hlca_sc3s", "variant": variant, "seed": seed,
        "step_seconds": step_seconds, "kmeans_seconds": log.total_seconds(),
        "logging_seconds": log.total_logging_seconds(),
        "step_seconds_net": step_seconds - log.total_logging_seconds(),
        "threads_requested": args.threads, "threadpools": pools, "faiss_threads": faiss_threads,
        "cuda_init_seconds": cuda_init_seconds, "warmup_seconds": warmup_seconds,
        "process_peak_rss_mb": peak_rss_mb(), "rss_before_mb": rss.before_mb,
        "step_peak_rss_mb": rss.peak_mb, "step_rss_delta_mb": rss.delta_mb,
        "cuda_peak_mb": cuda_peak_mb() if gpu else None,
        "backend": "+".join(backends), "n_cells": int(adata.n_obs), "warmup": bool(args.warmup),
        "ks": ks, "subsampled": subsampled,
    }
    (OUT_DIR / f"{stem}_run{suffix}.json").write_text(json.dumps(row, indent=2))
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()

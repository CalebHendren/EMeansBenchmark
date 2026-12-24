"""Build results/summary.csv, results/runs.csv and results/agreement.csv from the raw SC3s runs."""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from emeans_bench.metrics import label_metrics

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "hlca"
OUT = ROOT / "results"
VARIANTS = ["sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16"]
REFERENCE = {11: "ann_level_2", 24: "ann_level_3"}
NAME = re.compile(r"^(?P<variant>.+)_s(?P<seed>\d+)(?:_t(?P<threads>\d+))?_run\.json$")
FACILITY = "run_trials_miniBatchKMeans"  # the five k=72 runs on the PCs


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob("*_run.json")):  # *_run_warmup.json does not match
        m = NAME.match(f.name)
        r = json.loads(f.read_text())
        stem = f.name.removesuffix("_run.json")
        calls = pd.read_csv(RAW / f"{stem}_calls.csv")
        fac = calls[calls.site.str.endswith(FACILITY)]
        rows.append({
            "variant": m["variant"], "seed": int(m["seed"]),
            "threads": int(m["threads"]) if m["threads"] else None,
            "step_seconds": r["step_seconds"], "kmeans_seconds": r["kmeans_seconds"],
            "facility_inertia_mean": fac.inertia.mean(),
            "step_rss_delta_mb": r["step_rss_delta_mb"], "cuda_peak_mb": r["cuda_peak_mb"],
            "stem": stem,
        })
    return pd.DataFrame(rows)


def main() -> None:
    runs = load_runs()
    main_runs = runs[runs.threads.isna()].copy()
    assert main_runs.groupby("variant").seed.nunique().eq(5).all() and len(main_runs) == 20

    obs = ad.read_h5ad(ROOT / "data/processed/hlca_pca.h5ad", backed="r").obs
    labels = {}
    for i, r in main_runs.iterrows():
        lab = pd.read_parquet(RAW / f"{r.stem}_labels.parquet")
        assert (lab.index == obs.index).all()
        for k, ref in REFERENCE.items():
            y = lab[f"sc3s_{k}"].to_numpy()
            labels[r.variant, r.seed, k] = y
            for name, v in label_metrics(y, obs[ref]).items():
                main_runs.loc[i, f"{name}_k{k}"] = v
            main_runs.loc[i, f"n_clusters_k{k}"] = len(np.unique(y))

    pairs = []
    for k in REFERENCE:
        for a, b in itertools.combinations([(v, s) for v in VARIANTS for s in range(5)], 2):
            pairs.append({"k": k, "variant_a": a[0], "seed_a": a[1], "variant_b": b[0], "seed_b": b[1],
                          "ari": adjusted_rand_score(labels[*a, k], labels[*b, k])})
    pairs = pd.DataFrame(pairs)

    metrics = [c for c in main_runs.columns if c not in ("variant", "seed", "threads", "stem")]
    summary = main_runs.groupby("variant")[metrics].agg(["median", "min", "max"]).loc[VARIANTS]
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    base = summary.loc["sklearn"]
    summary.insert(0, "speedup_step", base.step_seconds_median / summary.step_seconds_median)
    summary.insert(1, "inertia_vs_sklearn_pct",
                   100 * (summary.facility_inertia_mean_median / base.facility_inertia_mean_median - 1))

    threads = runs[runs.threads.notna()].drop(columns="stem")
    main_runs.drop(columns=["stem", "threads"]).to_csv(OUT / "runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv")
    pairs.to_csv(OUT / "agreement.csv", index=False)
    threads.to_csv(OUT / "threads.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print(summary.T.round(3).to_string())
    pairs["pair"] = [" vs ".join(sorted((a, b), key=VARIANTS.index))
                     for a, b in zip(pairs.variant_a, pairs.variant_b)]
    print(pairs.groupby(["k", "pair"]).ari.agg(["median", "min", "max", "size"]).round(3).to_string())
    print(threads[["variant", "seed", "threads", "step_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()

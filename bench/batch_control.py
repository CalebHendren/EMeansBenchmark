"""Control: the unchanged SC3s step with scikit-learn's default batch size (1,024) instead of SC3s's 100.

Same warm-up and timer scope as pipelines/hlca_sc3s/run.py. Without arguments it starts one fresh process per
thread setting and seed (library default, 1 and 4 threads) and writes results/batch_control.csv.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import sc3s

from emeans_bench.calllog import CallLog
from emeans_bench.metrics import label_metrics
from emeans_bench.patch import SC3S_TARGETS, patched
from emeans_bench.resources import Timer

ROOT = Path(__file__).resolve().parents[1]
BATCH, SEEDS, THREADS = 1024, range(5), ("default", "1", "4")


def step(a, ks, seed):
    log = CallLog()
    with patched(SC3S_TARGETS, "sklearn", log), Timer(False) as t:
        sc3s.tl.consensus(a, n_clusters=list(ks), random_state=seed, batch_size=BATCH)
    return t.seconds, log


def one(threads: str, seed: int) -> None:
    kj = json.loads((ROOT / "results/hlca_k.json").read_text())
    ks = {int(kj["k_level2"]): "ann_level_2", int(kj["k_level3"]): "ann_level_3"}
    a = ad.read_h5ad(ROOT / "data/processed/hlca_pca.h5ad")
    idx = np.sort(np.random.default_rng(12345).choice(a.n_obs, 10_000, replace=False))
    sub = ad.AnnData(X=np.zeros((len(idx), 1), dtype="float32"), obs=a.obs.iloc[idx][[]].copy())
    sub.obsm["X_pca"] = np.asarray(a.obsm["X_pca"])[idx]
    step(sub, ks, seed)
    seconds, log = step(a, ks, seed)
    inertia = [r.inertia for r in log.records if r.site.endswith("run_trials_miniBatchKMeans")]
    row = {"batch_size": BATCH, "threads": threads, "seed": seed, "step_seconds": seconds,
           "facility_inertia_mean": np.mean(inertia),
           **{f"ari_k{k}": label_metrics(a.obs[f"sc3s_{k}"], a.obs[ref])["ari"] for k, ref in ks.items()}}
    print(json.dumps(row))


def main() -> None:
    rows = []
    for i, seed in enumerate(SEEDS):
        for threads in THREADS[::-1] if i % 2 else THREADS:
            env = dict(os.environ)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                env.pop(name, None)
                if threads != "default":
                    env[name] = threads
            out = subprocess.run([sys.executable, __file__, threads, str(seed)], env=env, check=True,
                                 capture_output=True, text=True).stdout
            rows.append(json.loads(out.splitlines()[-1]))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "results/batch_control.csv", index=False)
            time.sleep(10)


if __name__ == "__main__":
    one(sys.argv[1], int(sys.argv[2])) if len(sys.argv) == 3 else main()

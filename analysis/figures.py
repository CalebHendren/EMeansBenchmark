"""Draw the static figures: 17 cm wide, 600 dpi PNG.

Reads results/*.csv (analyze.py, bench/batch_control.py) and results/animation_lymphoid.npz (animate.py).
Titles are left out on purpose; the captions are in README.md.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

import faiss
from scipy.ndimage import gaussian_filter

from animate import K, SHORT, cells, nearest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
CM, DPI = 1 / 2.54, 600
VARIANTS = ["sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16"]
NAMES = {"sklearn": "K-Means, CPU", "emeans-cpu": "E-Means, CPU",
         "emeans-gpu-fp32": "E-Means, GPU (FP32)", "emeans-gpu-bf16": "E-Means, GPU (BF16)"}
KM, EM, THIRD = "#257de0", "#f47230", "#00b894"
INK, GRID = "#191919", "#dddddd"
MAPS = {  # scene: (level that sets the color, level that names the clusters, {type: (name, color)})
    "lymphoid": ("ann_finest_level", "ann_finest_level", {
        "CD4 T cells": ("CD4 T cells", "#257de0"), "CD8 T cells": ("CD8 T cells", "#f47230"),
        "T cells proliferating": ("Proliferating T cells", "#f2a600"), "NK cells": ("NK cells", "#00b894"),
        "B cells": ("B cells", "#6a4ce2"), "Plasma cells": ("Plasma cells", "#ee7fac")}),
    "atlas": ("ann_level_1", "ann_level_3", {
        "Epithelial": ("Epithelial", "#257de0"), "Immune": ("Immune", "#f47230"),
        "Endothelial": ("Endothelial", "#00b894"), "Stroma": ("Stroma", "#6a4ce2")})}
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False})


def color(v: str) -> str:
    return KM if v == "sklearn" else EM


def letter(ax, s) -> None:
    ax.annotate(s, (0, 1), xycoords="axes fraction", xytext=(-2, 6), textcoords="offset points",
                fontsize=9, fontweight="bold", ha="right", va="bottom")


def strip(ax, groups, fmt, dy=.10) -> None:
    """groups: (label, color, values). One point per run, a line at the median and its value above."""
    for i, (_, col, val) in enumerate(groups):
        val = pd.Series(np.asarray(val, dtype=float))
        ys = i + dy * (val.rank(method="first") % 2 * 2 - 1)  # so close runs stay visible
        ax.scatter(val, ys, s=16, color=col, edgecolor="white", lw=.5, zorder=3)
        m = val.median()
        ax.plot([m, m], [i - .25, i + .25], color=INK, lw=1.2, zorder=4)
        ax.text(m, i - .29, fmt.format(m), ha="center", va="bottom", fontsize=7)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(len(groups) - .5, -.72)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=.5)


def method_legend(fig, y=0.0) -> None:
    handles = [Line2D([], [], marker="o", ls="", color=KM, ms=4, label="K-Means run"),
               Line2D([], [], marker="o", ls="", color=EM, ms=4, label="E-Means run"),
               Line2D([], [], color=INK, lw=1.2, label="Median")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, handletextpad=.4, columnspacing=1.6)


def save(fig, name) -> None:
    fig.savefig(FIG / name, dpi=DPI, facecolor="white")
    plt.close(fig)


def seconds_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(1.5, 300)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("Clustering time (s, log scale)")


def borders(ax, x, cen) -> None:
    """Lines between neighboring clusters, only where there are cells."""
    (x0, y0), (x1, y1), n = x.min(0) - .5, x.max(0) + .5, 1600
    gx, gy = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    d, i = faiss.knn(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2).astype("float32"), cen.astype("float32"), 2)
    gap = (d[:, 1] - d[:, 0]) / (2 * np.linalg.norm(cen[i[:, 0]] - cen[i[:, 1]], axis=1))
    dens = gaussian_filter(np.histogram2d(x[:, 1], x[:, 0], bins=200, range=[(y0, y1), (x0, x1)])[0], 1.5)
    dens = np.kron(dens, np.ones((n // 200, n // 200)))
    rgba = np.zeros((n, n, 4))
    rgba[..., 3] = (gap.reshape(n, n) < 1.1 * (x1 - x0) / n) & (dens > .4)
    ax.imshow(rgba, extent=(x0, x1, y0, y1), origin="lower", interpolation="antialiased", zorder=3)


def spread(fig, ax, texts) -> None:
    """Nudge overlapping labels apart, up or down only."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    to_data = ax.transData.inverted()
    for _ in range(200):
        box = [t.get_window_extent().expanded(1.02, 1.08) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i):
                if box[i].overlaps(box[j]):
                    up, down = (i, j) if box[i].y0 + box[i].y1 > box[j].y0 + box[j].y1 else (j, i)
                    for t, step in ((texts[up], 1), (texts[down], -1)):
                        px = ax.transData.transform(t.get_position())
                        t.set_position(to_data.transform((px[0], px[1] + step)))
                    moved = True
        if not moved:
            break


def umap_figure(scene) -> None:
    z = np.load(RES / f"animation_{scene}.npz")
    x = z["x"]
    obs = ad.read_h5ad(ROOT / "data/processed/hlca_pca.h5ad", backed="r").obs
    obs = obs.iloc[cells(scene, obs)]
    by_color, by_name, types = MAPS[scene]
    group, name = obs[by_color].astype(str).to_numpy(), obs[by_name].astype(str).to_numpy()
    assert len(x) == len(obs) and set(group) == set(types)
    order = np.random.default_rng(0).permutation(len(x))  # no group drawn on top of the others
    fig, axes = plt.subplot_mosaic("AK;BC", figsize=(17 * CM, 17.6 * CM), layout="constrained")
    kw = {"s": .5, "lw": 0, "rasterized": True}
    axes["A"].scatter(*x[order].T, c=pd.Series(group[order]).map({k: v[1] for k, v in types.items()}), **kw)
    rows, labels = [], {"B": [], "C": []}
    for key, method, cen in (("B", "K-Means", z["km"][-1]), ("C", "E-Means", z["em"][-1])):
        ax, lab = axes[key], nearest(x, cen)[0]
        fill = {}
        for k in range(K):
            top = pd.Series(name[lab == k]).value_counts(normalize=True)
            top = top[top.index != "None"]
            fill[k] = types[pd.Series(group[lab == k]).mode()[0]][1]
            short = [SHORT.get(t, t).replace("T cells proliferating", "Prolif. T cells") for t in top.index[:2]]
            text = f"{short[0]}\n{top.iloc[0]:.0%}"
            if top.iloc[0] < .5 and len(top) > 1 and top.iloc[1] >= .2:  # no majority: name the runner-up too
                text += f"\n{short[1]}\n{top.iloc[1]:.0%}"
            labels[key].append(ax.text(*cen[k], text, ha="center", va="center", fontsize=5.6 if scene == "lymphoid" else 5, fontweight="bold", linespacing=.95, zorder=5,
                    bbox={"boxstyle": "round,pad=.15", "fc": "white", "ec": "none", "alpha": .8}))
            rows.append({"method": method, "cluster": k, "cells": int((lab == k).sum()), "main_type": top.index[0],
                         "share": top.iloc[0], "second_type": top.index[1] if len(top) > 1 else "",
                         "second_share": top.iloc[1] if len(top) > 1 else 0})
        ax.scatter(*x[order].T, c=pd.Series(lab[order]).map(fill), **kw)
        borders(ax, x, cen)
        ax.set_title(method, fontsize=8)
    pd.DataFrame(rows).round(4).to_csv(RES / f"cluster_types_{scene}.csv", index=False)
    axes["A"].set_title("Annotated in the atlas", fontsize=8)
    for key in "ABC":
        axes[key].set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal")
        letter(axes[key], key)
    n = pd.Series(group).value_counts()
    axes["K"].axis("off")
    a = axes["K"].legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=c, label=f"{lab} (n = {n[k]:,})")
                                  for k, (lab, c) in types.items()], loc="upper left", bbox_to_anchor=(.05, .95),
                         title="Cell type" if scene == "lymphoid" else "Compartment", alignment="left", fontsize=8)
    b = axes["K"].legend(handles=[Line2D([], [], color=INK, lw=1, label="Border between clusters"),
                                  Line2D([], [], marker="$\\mathbf{NK}$", ls="", ms=9, color=INK, mew=0,
                                         label="Most common cell type in the cluster,\nand its share of the cluster's cells")],
                         loc="upper left", bbox_to_anchor=(.05, .42), title="Clusters (B, C)", alignment="left", fontsize=8,
                         labelspacing=.9)
    axes["K"].add_artist(a)
    for leg in (a, b):
        leg.get_title().set(fontweight="bold", fontsize=8.5)
    for key, texts in labels.items():
        spread(fig, axes[key], texts)
    save(fig, f"umap_{scene}.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    runs, pairs = pd.read_csv(RES / "runs.csv"), pd.read_csv(RES / "agreement.csv")
    threads, batch = pd.read_csv(RES / "threads.csv"), pd.read_csv(RES / "batch_control.csv", dtype={"threads": str})
    by = {v: runs[runs.variant == v] for v in VARIANTS}
    batch1 = batch[batch.threads == "1"]  # the fastest K-Means setting measured
    cpu4 = threads[(threads.variant == "emeans-cpu") & (threads.threads == 4)]  # the fastest E-Means CPU setting

    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 6.4 * CM), layout="constrained")
    strip(axes[0], [(NAMES[v], color(v), by[v].step_seconds) for v in VARIANTS], "{:.1f}")
    strip(axes[1], [("K-Means, CPU (tuned)", KM, batch1.step_seconds), ("E-Means, CPU (tuned)", EM, cpu4.step_seconds),
                    *((NAMES[v], EM, by[v].step_seconds) for v in VARIANTS[2:])], "{:.1f}")
    for ax, s in zip(axes, "AB"):
        seconds_axis(ax)
        letter(ax, s)
    method_legend(fig)
    save(fig, "runtime.png")

    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 6.4 * CM), layout="constrained", sharey=True)
    for ax, k in zip(axes, (11, 24)):
        strip(ax, [(NAMES[v], color(v), by[v][f"ari_k{k}"]) for v in VARIANTS], "{:.2f}")
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"ARI, {k} cell types")
    strip(axes[2], [(NAMES[v], color(v), by[v].facility_inertia_mean / 1e6) for v in VARIANTS], "{:.2f}")
    axes[2].set_xlim(13.85, 14.85)
    axes[2].set_xlabel("Inertia (×10$^6$)")
    for ax, s in zip(axes, "ABC"):
        letter(ax, s)
    method_legend(fig)
    save(fig, "quality.png")

    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 5.2 * CM), layout="constrained", sharey=True)
    a_sk, b_sk = pairs.variant_a == "sklearn", pairs.variant_b == "sklearn"
    groups = {"K-Means vs K-Means": (a_sk & b_sk, KM), "K-Means vs E-Means": (a_sk ^ b_sk, "#8a8a8a"),
              "E-Means vs E-Means": (~a_sk & ~b_sk, EM)}
    for ax, k, s in zip(axes, (11, 24), "AB"):
        strip(ax, [(n, c, pairs[m & (pairs.k == k)].ari) for n, (m, c) in groups.items()], "{:.2f}")
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"ARI between two runs, {k} clusters")
        letter(ax, s)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="Pair of runs"),
                        Line2D([], [], color=INK, lw=1.2, label="Median")],
               loc="outside lower center", ncols=2, handletextpad=.4)
    save(fig, "agreement.png")

    default = runs[runs.variant.isin(["sklearn", "emeans-cpu"])].assign(threads="default")
    t = pd.concat([threads.assign(threads=threads.threads.astype(int).astype(str)), default])
    order = ["1", "4", "8", "default"]
    fig, ax = plt.subplots(figsize=(11 * CM, 7.4 * CM), layout="constrained")
    big = batch.assign(variant="big")
    series = [(t[t.variant == "sklearn"], KM, "o", "-", "K-Means, batch size 100 (SC3s default)"),
              (big, KM, "s", "--", "K-Means, batch size 1,024"),
              (t[t.variant == "emeans-cpu"], EM, "o", "-", "E-Means")]
    for d, col, mark, ls, lab in series:
        have = [n for n in order if (d.threads == n).any()]
        pos = [order.index(n) for n in have]
        med = [d[d.threads == n].step_seconds.median() for n in have]
        ax.plot(pos, med, color=col, marker=mark, ls=ls, lw=1.2, ms=4.5, label=lab)
        for p, n in zip(pos, have):
            v = d[d.threads == n].step_seconds
            ax.scatter([p] * len(v), v, s=5, color=col, alpha=.45, lw=0)
    ax.set_xticks(range(4), ["1", "4", "8", "Library default"])
    ax.set_xlabel("CPU threads")
    ax.set_yscale("log")
    ax.set_ylim(4, 260)
    ax.set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_ylabel("Clustering time (s, log scale)")
    ax.grid(axis="y", color=GRID, lw=.5)
    fig.legend(loc="outside upper center", ncols=1)
    save(fig, "threads.png")

    for scene in MAPS:
        umap_figure(scene)


if __name__ == "__main__":
    main()

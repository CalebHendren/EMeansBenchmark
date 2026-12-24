"""Animate K-Means (Lloyd) and E-Means on 2-D UMAPs of lung atlas cells, on one clock, passes over the data.

Two scenes: "lymphoid" (every T, NK and B cell; both methods start from the same points) and "atlas" (a random
sample of all cells; each method starts its default way, k-means++ or random cells). An illustration, not the
benchmark: SC3s clusters 25 principal components of all 584,944 cells.
Writes results/figures/{lymphoid,atlas}.gif and .mp4, the paths to results/animation_*.npz, and the final losses of
ten seeds to results/animation_seeds_*.csv.
"""
from __future__ import annotations

import colorsys
import subprocess
import sys
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd
from faiss.contrib.e_means import NumpyEmeans
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
GROUP, SAMPLE, K, SEEDS, CLUMP = "Lymphoid", 100_000, 24, range(10), 2000
TITLES = {  # scene: (title, subtitle)
    "lymphoid": ("K-Means and E-Means on {n:,} lung immune cells",
                 "T, NK and B cells from the Human Lung Cell Atlas, {k} clusters, same starting points"),
    "atlas": ("K-Means and E-Means on {n:,} human lung cells",
              "Random sample of the Human Lung Cell Atlas, {k} clusters, each method's default start")}
SIZE, PW, PH, TOP = 1080, 532, 560, 168  # canvas, panel width and height, panel top
FPS, WAIT, RACE, TAIL, HOLD = 25, 14, 170, 120, 60  # frames: the start, E-Means' 5 passes, the rest of K-Means, the end
SLOW = 2.6  # how strongly the clock slows down at the start
BG = np.array([7, 8, 16]) / 255
INK, INK2, KM, EM = (240, 242, 250), (140, 146, 168), (74, 163, 255), (255, 122, 48)
FONT = "/usr/share/fonts/noto/NotoSans-{}.ttf"


# ------------------------------------------------------------------ data and the two methods
def cells(scene, obs) -> np.ndarray:
    """Row numbers of the cells a scene shows."""
    if scene == "lymphoid":
        return np.flatnonzero(obs.ann_level_2 == GROUP)
    return np.sort(np.random.default_rng(0).choice(len(obs), SAMPLE, replace=False))


def embed(scene) -> np.ndarray:
    import umap

    a = ad.read_h5ad(ROOT / "data/processed/hlca_pca.h5ad")
    x = np.asarray(a.obsm["X_pca"])[cells(scene, a.obs), :25]
    look = {"n_neighbors": 50, "min_dist": .6, "spread": 1.5} if scene == "lymphoid" else {"min_dist": .3}
    return umap.UMAP(random_state=0, **look).fit_transform(x).astype("float32")


SHORT = {"T cell lineage": "T cells", "Innate lymphoid cell NK": "NK cells", "B cell lineage": "B cells",
         "Multiciliated lineage": "Multiciliated", "EC arterial": "Arterial EC", "EC capillary": "Capillary EC",
         "EC venous": "Venous EC", "Lymphatic EC mature": "Lymphatic EC", "Submucosal Secretory": "Submucosal gland"}


def type_names(x) -> list:
    """(name, position) of each level 3 type with at least 1% of the atlas scene's cells, at its densest spot."""
    obs = ad.read_h5ad(ROOT / "data/processed/hlca_pca.h5ad", backed="r").obs
    t = obs.ann_level_3.astype(str).to_numpy()[cells("atlas", obs)]
    out = []
    for name, n in pd.Series(t).value_counts().items():
        if n >= .01 * len(t) and name != "None":
            p = x[t == name]
            h, ex, ey = np.histogram2d(*p.T, bins=60)
            i, j = np.unravel_index(gaussian_filter(h, 2).argmax(), h.shape)
            out.append((SHORT.get(name, name), np.array([(ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2])))
    return out


def nearest(x, c):
    d, i = faiss.knn(x, np.ascontiguousarray(c, dtype="float32"), 1)
    return i[:, 0], float(d.sum()) / len(x)


def lloyd(x, c):
    """Centroids after every pass; stops when no cell changes cluster."""
    path, prev = [c.copy()], None
    for _ in range(1000):
        lab, _ = nearest(x, c)
        if prev is not None and (lab == prev).all():
            break
        prev, c = lab, c.copy()
        n = np.bincount(lab, minlength=len(c))
        for j in range(2):
            s = np.bincount(lab, weights=x[:, j], minlength=len(c))
            c[n > 0, j] = (s[n > 0] / n[n > 0]).astype("float32")
        path.append(c.copy())
    return np.array(path), np.arange(len(path), dtype=float)


def emeans(x, c, seed):
    """The library's documented batch loop with default settings; centroids after every mini-batch."""
    em = NumpyEmeans(2, len(c), seed=seed)
    em.begin(len(x), c)
    rng, b = np.random.default_rng(seed), em.recipe["batch_size"]
    path, t, seen = [c.copy()], [0.0], 0
    for rows in em.recipe["epoch_rows"]:
        order = rng.permutation(len(x))[:rows]
        for i in range(0, rows, b):
            batch = x[order[i:i + b]]
            em.update(em.accumulate(batch))
            seen += len(batch)
            path.append(em.current_centroids().copy())
            t.append(seen / len(x))
        em.end_epoch()
    path[-1] = em.finalize().copy()
    return np.array(path), np.array(t)


def start_points(x, seed, scene):
    """(K-Means start, E-Means start)."""
    rng = np.random.default_rng(seed)
    if scene == "lymphoid":  # the same K cells for both, from the CLUMP cells nearest the middle of the map
        near = np.argsort(((x - np.median(x, axis=0)) ** 2).sum(1))[:CLUMP]
        c = x[rng.choice(near, K, replace=False)]
        return c.copy(), c.copy()
    return (kmeans_plusplus(x, K, random_state=seed)[0].astype("float32"),
            x[rng.choice(len(x), K, replace=False)].copy())


def at(path, t, when):
    """Centroids at time `when`, linear between recorded positions; the last one after the end."""
    if when >= t[-1]:
        return path[-1]
    i = int(np.searchsorted(t, when, side="right")) - 1
    w = (when - t[i]) / (t[i + 1] - t[i])
    return (1 - w) * path[i] + w * path[i + 1]


# ------------------------------------------------------------------ drawing
def neon(centers, sat=.78, val=1.0) -> np.ndarray:
    """K bright hues, arranged so that touching clusters get hues far apart."""
    hues = np.arange(K) / K
    tri = Delaunay(centers).simplices
    edges = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0)

    def worst(p):
        d = np.abs(p[edges[:, 0]] - p[edges[:, 1]])
        return np.sort(np.minimum(d, 1 - d))[:12].mean()

    rng = np.random.default_rng(0)
    best, score = hues, 0
    for _ in range(20_000):
        p = rng.permutation(hues)
        if (s := worst(p)) > score:
            best, score = p, s
    return np.array([colorsys.hsv_to_rgb(h, sat, val) for h in best])


def cluster_colors(km_end, em_end, sat=.78, val=1.0):
    """(K-Means colors, E-Means colors); clusters that end closest share a color."""
    colors = neon(em_end, sat, val)
    a, b = linear_sum_assignment(cdist(km_end, em_end))
    km_colors = np.empty_like(colors)
    km_colors[a] = colors[b]
    return km_colors, colors


class Panel:
    """One method: its cells, borders, centroids, trails, drawn as added light."""

    def __init__(self, x, path, t, colors, scale, offset):
        self.path, self.t, self.colors = path, t, colors
        self.scale, self.offset = scale, offset
        self.x = x
        px = self.to_px(x)
        ij = np.clip(np.round(px).astype(int), 0, [PW - 1, PH - 1])
        self.flat = ij[:, 1] * PW + ij[:, 0]
        yy, xx = np.mgrid[0:PH, 0:PW]
        self.pixels = np.stack([xx.ravel(), yy.ravel()], 1).astype("float32")
        dens = gaussian_filter(np.bincount(self.flat, minlength=PW * PH).reshape(PH, PW).astype(float), 5)
        self.mask = np.clip(dens / np.percentile(dens[dens > 0], 45), 0, 1)
        self.flash, self.trail = np.zeros(len(x)), np.zeros((PH, PW, 3))
        self.lab, self.prev, self.rings = None, None, []

    def to_px(self, p):
        q = (p - self.offset) * self.scale
        return np.stack([q[:, 0] + PW / 2, PH / 2 - q[:, 1]], 1)

    def splat(self, img, pts, col, sigma, gain):
        for (cx, cy), c in zip(pts, col):
            r = int(4 * sigma) + 1
            x0, x1 = max(0, int(cx) - r), min(PW, int(cx) + r + 1)
            y0, y1 = max(0, int(cy) - r), min(PH, int(cy) + r + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.exp(-(np.arange(x0, x1) - cx) ** 2 / (2 * sigma ** 2))
            gy = np.exp(-(np.arange(y0, y1) - cy) ** 2 / (2 * sigma ** 2))
            img[y0:y1, x0:x1] += gain * (gy[:, None] * gx[None])[..., None] * c

    def frame(self, when) -> np.ndarray:
        c = at(self.path, self.t, when).astype("float32")
        lab, _ = nearest(self.x, c)
        self.flash *= .80
        if self.lab is not None:
            self.flash[lab != self.lab] = 1
        self.lab = lab
        # cells, slightly brighter for a moment after they switch cluster
        w = self.flash[:, None]
        col = (self.colors[lab] * (1 - .30 * w) + .30 * w) * (.55 + .22 * w)
        cells = np.stack([np.bincount(self.flat, weights=col[:, j], minlength=PW * PH) for j in range(3)], 1)
        cells = cells.reshape(PH, PW, 3)
        glow = gaussian_filter(cells, (7, 7, 0))
        img = 1.05 * gaussian_filter(cells, (.55, .55, 0)) + .85 * glow
        # borders between territories
        cp = self.to_px(c).astype("float32")
        d, i = faiss.knn(self.pixels, cp, 2)
        gap = (d[:, 1] - d[:, 0]) / (2 * np.linalg.norm(cp[i[:, 0]] - cp[i[:, 1]], axis=1) + 1e-6)
        edge = (np.exp(-(gap / 1.1) ** 2) + .12 * np.exp(-(gap / 5) ** 2)).reshape(PH, PW) * self.mask
        img += .6 * edge[..., None] * np.array([.75, .85, 1])
        # comet trails; a revived centroid jumps, so it gets a ring where it lands instead of a line
        self.trail *= .86
        if self.prev is not None:
            for a, b, k in zip(self.prev, cp, self.colors):
                step = np.linalg.norm(b - a)
                if step > 70:
                    self.rings.append([b, k, 0, 26, .35])
                elif step > .15:
                    n = int(step / 1.5) + 1
                    s = np.linspace(0, 1, n, endpoint=False)[:, None]
                    self.splat(self.trail, a + (b - a) * s, [.6 * k + .4] * n, 1.2, .22)
        self.prev = cp
        img += self.trail
        for r in self.rings:
            p, k, age, reach, gain = r
            rad = reach * (1 - (1 - age / 26) ** 2)
            dist = np.hypot(self.pixels[:, 0] - p[0], self.pixels[:, 1] - p[1]).reshape(PH, PW)
            img += (gain * (1 - age / 26) * np.exp(-((dist - rad) / 2.2) ** 2))[..., None] * (.6 * k + .4)
            r[2] += 1
        self.rings = [r for r in self.rings if r[2] < 26]
        self.splat(img, cp, self.colors, 8, .3)
        self.splat(img, cp, np.ones((K, 3)), 2.8, 2.2)
        return 1 - np.exp(-1.25 * img)


def font(style, size):
    return ImageFont.truetype(FONT.format(style), size)


def legend(colors) -> Image.Image:
    """The key under the two maps, drawn with the same marks as the maps."""
    h = 56
    light = np.zeros((h, SIZE, 3))
    yy, xx = np.mgrid[0:h, 0:SIZE]
    spot = lambda cx, s: np.exp(-((xx - cx) ** 2 + (yy - h / 2) ** 2) / (2 * s ** 2))[..., None]  # noqa: E731
    names = ("Color = cluster", "Cluster center", "Cell switching cluster", "Center jumped")
    icon, f = (78, 34, 34, 34), font("Medium", 19)
    width = [i + f.getlength(n) for i, n in zip(icon, names)]
    gap = (SIZE - 40 - sum(width)) / 3
    lefts = [20 + sum(width[:i]) + gap * i for i in range(4)]
    xs = [a + 13 for a in lefts]
    light += 2.2 * spot(xs[1], 2.8) + .3 * spot(xs[1], 8) * np.array([.3, .7, 1])
    rng = np.random.default_rng(3)
    for dx, dy in rng.normal(0, 5, (34, 2)):
        light[int(np.clip(h / 2 + dy, 0, h - 1)), int(xs[2] + dx)] += .9
    dist = np.hypot(xx - xs[3], yy - h / 2)
    light += (.7 * np.exp(-((dist - 13) / 1.8) ** 2))[..., None] * np.array([.8, .9, 1])
    im = Image.fromarray(((BG + (1 - np.exp(-1.25 * light)) * (1 - BG)) * 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(colors[:: len(colors) // 6][:6]):
        d.rectangle([lefts[0] + 12 * i, h / 2 - 8, lefts[0] + 9 + 12 * i, h / 2 + 8], fill=tuple(int(v * 225) for v in c))
    for x, i, t in zip(lefts, icon, names):
        d.text((x + i, h / 2), t, font=f, fill=INK, anchor="lm")
    return im


def clock(last) -> np.ndarray:
    """Passes shown at each frame: slow at first, then speeding up until K-Means stops."""
    race = 5 * (np.arange(RACE) / RACE) ** SLOW
    v, f = 5 * SLOW / RACE, np.arange(1, TAIL + 1)
    a = max(0.0, (last - 5 - v * TAIL) / TAIL ** 2)
    return np.concatenate([np.zeros(WAIT), race, np.minimum(5 + v * f + a * f ** 2, last), np.full(HOLD, float(last))])


def main(scene) -> None:
    cache = ROOT / "results" / f"animation_{scene}.npz"
    FIG.mkdir(parents=True, exist_ok=True)
    x = np.load(cache)["x"] if cache.exists() else embed(scene)
    runs, rows = {}, []
    for seed in SEEDS:
        a, b = start_points(x, seed, scene)
        km, em = lloyd(x, a), emeans(x, b, seed)
        runs[seed] = km, em
        rows.append({"seed": seed, "kmeans_loss": nearest(x, km[0][-1])[1], "kmeans_passes": len(km[0]) - 1,
                     "emeans_loss": nearest(x, em[0][-1])[1], "emeans_passes": em[1][-1]})
    seeds = pd.DataFrame(rows).set_index("seed")
    seeds.to_csv(ROOT / "results" / f"animation_seeds_{scene}.csv")
    gap = seeds.kmeans_loss / seeds.emeans_loss
    seed = int((gap - gap.median()).abs().idxmin())  # a typical race, not the most lopsided one
    print(seeds.assign(gap=gap).round(3).to_string(), "\nmedian gap", round(gap.median(), 3), "animated seed", seed)
    (km, km_t), (em, em_t) = runs[seed]
    np.savez_compressed(cache, x=x, km=km, km_t=km_t, em=em, em_t=em_t)

    when = clock(km_t[-1])
    loss = {"km": [nearest(x, at(km, km_t, w))[1] for w in when], "em": [nearest(x, at(em, em_t, w))[1] for w in when]}
    lo, hi = np.percentile(x, .05, axis=0), np.percentile(x, 99.95, axis=0)
    scale = min((PW - 36) / (hi - lo)[0], (PH - 36) / (hi - lo)[1])
    km_colors, colors = cluster_colors(km[-1], em[-1])
    panels = {"km": Panel(x, km, km_t, km_colors, scale, (lo + hi) / 2),
              "em": Panel(x, em, em_t, colors, scale, (lo + hi) / 2)}
    left = {"km": 4, "em": SIZE - PW - 4}

    # loss chart geometry
    cx0, cx1, cy0, cy1 = 60, SIZE - 60, 890, 1008
    every = loss["km"] + loss["em"]
    lo_l, hi_l = np.log(min(every)), np.log(max(every))
    top = lambda v: cy1 - 8 - (np.log(v) - lo_l) / (hi_l - lo_l) * (cy1 - 8 - cy0)  # noqa: E731
    lx = lambda w: cx0 + w / when[-1] * (cx1 - cx0)  # noqa: E731

    key_strip = legend(colors)
    names = type_names(x) if scene == "atlas" else []
    out = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
           "-movflags", "+faststart", str(FIG / f"{scene}.mp4")]
    ff = subprocess.Popen(out, stdin=subprocess.PIPE)
    for f, w in enumerate(when):
        canvas = np.zeros((SIZE, SIZE, 3))
        for key, p in panels.items():
            canvas[TOP:TOP + PH, left[key]:left[key] + PW] = p.frame(w)
        rgb = BG + canvas * (1 - BG)
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"))
        d = ImageDraw.Draw(im)
        for y, t, f_, fill in zip((44, 86), TITLES[scene], (font("Bold", 36), font("Regular", 21)), (INK, INK2)):
            d.text((SIZE / 2, y), t.format(n=len(x), k=K), font=f_, fill=fill, anchor="mm")
        for key, name, c in (("km", "K-MEANS", KM), ("em", "E-MEANS", EM)):
            mid = left[key] + PW / 2
            d.text((mid, 140), name, font=font("Black", 40), fill=c, anchor="mm")
            p = panels[key]
            done = w >= p.t[-1]
            txt = f"DONE in {p.t[-1]:.0f} passes" if done else f"pass {w:.1f}"
            d.text((mid, 748), txt, font=font("Bold", 27), fill=INK if done else INK2, anchor="mm")
        im.paste(key_strip, (0, 780))
        for ox, p in zip(left.values(), panels.values()):
            for name, pos in names:
                cx, cy = p.to_px(pos[None])[0]
                w_ = font("Bold", 15).getlength(name) / 2 + 4
                d.text((ox + np.clip(cx, w_, PW - w_), TOP + cy), name, font=font("Bold", 15), fill=INK, anchor="mm",
                       stroke_width=3, stroke_fill=tuple(int(v * 255) for v in BG))
        for ox in left.values():  # axis marks
            d.line([(ox + 14, 690), (ox + 14, 728), (ox + 52, 728)], fill=INK2, width=2)
            d.text((ox + 58, 728), "UMAP 1", font=font("Regular", 14), fill=INK2, anchor="lm")
            d.text((ox + 8, 680), "UMAP 2", font=font("Regular", 14), fill=INK2, anchor="lm")
        d.line([(cx0, cy1), (cx1, cy1)], fill=(48, 52, 70), width=1)
        for key, c in (("km", KM), ("em", EM)):
            stop = min(f, int(np.argmax(when >= panels[key].t[-1])))
            pts = [(lx(when[j]), top(loss[key][j])) for j in range(stop + 1)]
            if len(pts) > 1:
                d.line(pts, fill=c, width=4, joint="curve")
            px, py = pts[-1]
            d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=c)
            if w >= panels[key].t[-1]:
                d.text((min(px - 8, cx1 - 52), py - 34), f"{loss[key][f]:.3f}", font=font("Bold", 22), fill=INK,
                       anchor="lm")
        d.text((cx0, 866), "Error, log scale (lower is better)", font=font("Regular", 19), fill=INK2, anchor="lm")
        ticks = [5] + ([t for t in range(20, int(when[-1]) + 1, 20) if when[-1] > 60] or [t for t in range(10, int(when[-1]) + 1, 5)])
        for tick in [0, *ticks]:
            d.text((lx(tick), cy1 + 17), str(tick), font=font("Regular", 17), fill=INK2, anchor="mm")
        d.text((SIZE / 2, cy1 + 44), "Passes over the data", font=font("Regular", 19), fill=INK2, anchor="mm")
        ff.stdin.write(np.asarray(im).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(FIG / f"{scene}.mp4"), "-vf",
                    "fps=12.5,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0",
                    str(FIG / f"{scene}.gif")], check=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or TITLES:
        main(name)

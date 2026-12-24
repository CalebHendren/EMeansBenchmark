# E-Means in a single-cell pipeline

Meta's FAIR lab released [E-Means](https://arxiv.org/abs/2611.09501), a replacement for K-Means, inside the
[faiss](https://github.com/facebookresearch/faiss) library. Their paper tests it on machine learning data. I wanted to
know what happens in a bioinformatics pipeline, so I swapped it into SC3s, a tool that groups single cells into types,
and ran it on the Human Lung Cell Atlas with an Intel Core i9-12900HK, 32 GB of RAM and an NVIDIA GeForce RTX 3070 Ti
Laptop GPU (8 GB).

![K-Means and E-Means moving their cluster centers on a map of 74,121 lung immune cells](results/figures/lymphoid.gif)

## Short version

- With SC3s as it ships, E-Means cut the clustering step from 157 s to 28 s on the CPU and to about 2 s on the GPU.
- Most of that gap comes from a K-Means setting inside SC3s. After tuning both methods, E-Means on the CPU was about 3x
  faster than K-Means on the CPU, and E-Means on the GPU about 7x faster. I did not test K-Means on a GPU.
- Neither method was clearly better at finding the known cell types.

## Results with SC3s as it ships

SC3s clustering step on 584,944 cells, 5 runs per method, every setting at its default:

| Method | Median time | Range | Speedup | Loss vs K-Means | ARI, 11 types | ARI, 24 types |
|---|---|---|---|---|---|---|
| K-Means (scikit-learn) | 156.8 s | 124.4 to 210.1 s | 1x | | 0.51 | 0.51 |
| E-Means, CPU | 27.8 s | 26.0 to 34.5 s | 5.6x | 3.4% lower | 0.49 | 0.50 |
| E-Means, GPU, FP32 | 2.5 s | 2.1 to 3.1 s | 62x | 3.5% lower | 0.49 | 0.47 |
| E-Means, GPU, BF16 | 2.2 s | 2.2 to 2.7 s | 70x | 3.6% lower | 0.49 | 0.48 |

- **Time.** E-Means was faster in every run. The two GPU versions overlap, so neither one wins.
- **Loss.** This is the squared distance from each cell to its cluster center in SC3s's main step (72 clusters). Every
  E-Means run ended lower than every K-Means run.
- **Match with known cell types.** The adjusted Rand index (ARI) compares the clusters with the atlas's own labels; 1 is a
  perfect match. The E-Means medians are 0.02 to 0.04 lower, and the runs of all four methods overlap. Five runs are too
  few to call that a real difference.
- **Is one better?** Not clearly. K-Means has the higher median ARI at both levels. By a second measure, normalized mutual
  information (NMI), K-Means is ahead with 11 types (0.75 against 0.73 to 0.74) and E-Means with 24 (0.74 to 0.75 against
  0.73). E-Means is better on time and on loss.
- **Same clusters?** A K-Means run and an E-Means run agree about as well as two K-Means runs with different seeds
  (median ARI 0.84 and 0.83 with 11 clusters, 0.67 and 0.66 with 24).

![Loss and match with the known cell types](results/figures/quality.png)

**Figure 1.** Quality of the SC3s clusters with every setting at its default. (A) ARI against the 11 cell types at atlas
level 2. (B) ARI against the 24 cell types at level 3. (C) Inertia of the main step (72 clusters), averaged over its five
repeats; the axis does not start at zero. Five runs per method.

![Agreement between runs](results/figures/agreement.png)

**Figure 2.** Agreement between pairs of runs, for (A) 11 and (B) 24 clusters. The E-Means runs are the CPU, FP32 and BF16
versions together.

## How much of the speedup is E-Means?

Less than the table suggests. SC3s tells scikit-learn to work through the data 100 cells at a time, and scikit-learn's own
default is 1,024. E-Means picks its own batch size and ignores that setting. The number of CPU threads also matters for both
methods. So I changed both settings and timed the step again, 5 runs each:

| Setting | 1 thread | 4 threads | 8 threads | Default threads |
|---|---|---|---|---|
| K-Means, batches of 100 (SC3s) | 117.8 s | 128.6 s | 151.4 s | 156.8 s |
| K-Means, batches of 1,024 | **16.5 s** | 17.1 s | not run | 33.2 s |
| E-Means, CPU | 7.8 s | **5.4 s** | 8.5 s | 27.8 s |

Comparing the fastest setting I measured for each (bold), E-Means on the CPU is 3.1x faster than K-Means. On the GPU it is
6.6x (FP32) to 7.4x (BF16) faster than K-Means on the CPU. The larger batches also closed most of the gap in loss: E-Means ends about 1% lower
instead of 3 to 4%. K-Means with
the larger batches matched the cell types about as well as before (median ARI 0.50 with both 11 and 24 types).

If you use SC3s today, `sc3s.tl.consensus(..., batch_size=1024)` with one thread made it 9.5x faster here without E-Means.

![Clustering time](results/figures/runtime.png)

**Figure 3.** Time of the SC3s clustering step on 584,944 cells, (A) with every setting at its default and (B) with each CPU
method at the fastest setting measured: K-Means with batches of 1,024 on 1 thread, E-Means on 4 threads. The GPU runs are the
same in both panels. Five runs per method. CPU: Intel Core i9-12900HK. GPU: NVIDIA GeForce RTX 3070 Ti Laptop GPU.

![Time by thread count](results/figures/threads.png)

**Figure 4.** Clustering time by number of CPU threads. Large markers are medians, small ones the five runs. K-Means with
batches of 1,024 was not run on 8 threads.

## What I ran

- **Data:** [Human Lung Cell Atlas](https://doi.org/10.1038/s41591-023-02327-2) core, 584,944 cells from 107 donors and 14
  datasets, downloaded from CELLxGENE (CC BY 4.0).
- **Pipeline:** [SC3s](https://doi.org/10.1186/s12859-022-05085-z) 0.1.1, `sc3s.tl.consensus`, asked for 11 and 24
  clusters, the number of labeled cell types at levels 2 and 3 of the atlas.
- **Preparation**, once for all methods and not timed: filter genes, normalize, log, pick variable genes, 50 principal
  components. SC3s's own README has no normalization or variable-gene step; I added both, following the scanpy tutorial it
  links to.
- **The swap:** SC3s calls scikit-learn's `MiniBatchKMeans`. During a run, that class is replaced by one with the same
  interface that calls E-Means. SC3s's code is not edited, and E-Means keeps its defaults (5 passes over the data).
- **What is timed:** the whole `consensus` call. GPU times include copying the data to the GPU. Each run is a new process and
  does a small untimed warm-up first, because the GPU code compiles on first use.
- **Extra work inside the timer:** computing the loss for my logs takes 0.5 to 0.9 seconds per run, and one more E-Means
  pass assigns each cell to its final center. Both make the E-Means speedups slightly smaller.
- **Cells without a label** (3,286 at the 24-type level) are left out of the ARI.
- **Hardware:** Intel Core i9-12900HK (14 cores, 20 threads), 32 GB RAM, NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB).
- **System:** CachyOS (Linux 7.4), NVIDIA driver 620.85.
- **Versions:** faiss-cpu 1.16.1, scikit-learn 1.10.0, PyTorch 2.16.0 (CUDA 13.2), Python 3.12.

## Things to know before you use E-Means

- **Your FP32 data becomes BF16 on the GPU.** `Emeans` converts it without a message. For real FP32, use
  `QuantizedEmeans(d, k, quantizer=None)`. The FP32 row above does that.
- **It starts from random points, not k-means++.** That can matter on small or repetitive data. In a small synthetic SC3s
  test with six clear groups, E-Means on CPU found them in 8 of 10 seeds and scored ARI 0.68 in the other two; K-Means
  found them in all ten.
- **It has no sample weights.** SC3s makes ten small weighted K-Means calls on 72 points each. Those stay on scikit-learn
  in every row of the table and take milliseconds.

## Limitations

- One pipeline, one dataset, one computer, 5 runs per method.
- K-Means ran only on the CPU, so the GPU rows show E-Means plus the GPU, not E-Means alone.
- I tried two batch sizes and a few thread counts for K-Means, not a full search. Batches above 1,024 may be faster still.
- Some of the thread runs shared the computer with light work on one CPU core. The runs with larger batches were a separate,
  later session.
- The baseline is the mini-batch K-Means that SC3s uses, not the classic full-data version.
- The number of clusters comes from the atlas's labels. In a new study you would not have those.
- The CPU and GPU slow down when they get hot. I rotated the order of the methods so that no method always ran after the slowest one.
- An earlier test on a small tumor-tissue dataset with another pipeline gave about 2x. I set it aside to keep this to one
  dataset, so expect smaller gains on smaller jobs.

## The animations

They show classic K-Means and E-Means finding 24 clusters on flat maps (UMAP) of the atlas. They illustrate how the two methods
move and are separate from the benchmark, which uses 25 principal components of all 584,944 cells, mini-batch K-Means, and
much larger E-Means batches.

- **Clock.** Both panels count passes over the data. The video slows down at the start and speeds up after pass 5.
- **Colors.** Clusters that end closest to each other share a color in both panels.
- **Movement.** K-Means moves once per pass, so its motion and error within a pass are filled in between real steps. When a
  center jumps to another place, a ring marks where it lands.
- **Seed.** Each animation shows the one of ten seeds whose error ratio is closest to the median.

### Immune cells

The animation at the top shows all 74,121 lymphoid cells. They blend into each other, so there are no obvious groups to find.
Both methods get the same 24 points, picked at random near the middle of the map. That is not how either one normally starts.
It makes the movement easy to see.

Over ten seeds, K-Means needed 99 to 192 passes to stop (median 123) and E-Means took its fixed 5. They ended at about the same
error (median 2.20 for both). K-Means improves very little in most of its passes, so it could be stopped much earlier.

![Lymphoid cells by type and by cluster](results/figures/umap_lymphoid.png)

**Figure 5.** The cells in the animation at the top. (A) Cell types from the atlas. (B) Final K-Means clusters. (C) Final
E-Means clusters. Each cluster has the color and name of its most common cell type and that type's share of the cluster.
Where no type reaches half, the second one is named too if it has at least 20%. n = 74,121 cells.

### Whole atlas

![K-Means and E-Means on 100,000 cells from the whole atlas](results/figures/atlas.gif)

This one shows a random sample of 100,000 cells of every type. Each method starts its default way: k-means++ for K-Means,
random cells for E-Means. Over ten seeds, K-Means needed 27 to 84 passes (median 42) and ended at an error of 1.69 to 1.83
(median 1.73). E-Means ended at 1.67 to 1.71 (median 1.67). Names mark where each cell type is densest; types with
fewer than 1% of the cells are not named.

![Whole-atlas sample by compartment and by cluster](results/figures/umap_atlas.png)

**Figure 6.** The cells in the whole-atlas animation. (A) Compartments from the atlas (level 1). (B) Final K-Means clusters.
(C) Final E-Means clusters. Clusters are colored by compartment and named after their most common level 3 cell type, as in
Figure 5. Shares count all cells in the cluster, including those the atlas leaves without a level 3 type (up to 40%, in one
stromal cluster). AT1 and AT2: alveolar type 1 and 2 cells. EC: endothelial cells. NK: natural killer cells.
n = 100,000 cells.

The full cluster compositions are in [`results/cluster_types_lymphoid.csv`](results/cluster_types_lymphoid.csv) and
[`results/cluster_types_atlas.csv`](results/cluster_types_atlas.csv).

## Run it yourself

Needs Linux, [uv](https://docs.astral.sh/uv/), ffmpeg, about 32 GB of RAM and an NVIDIA GPU for the GPU rows. The animations
use the Noto Sans font from its Arch Linux path; on other systems, change `FONT` in `analysis/animate.py`.

```bash
bash envs/setup.sh
PY=.venv-sc3s/bin/python
$PY pipelines/hlca_sc3s/prepare.py                  # downloads 5.9 GB, then prepares it
python3 bench/run_matrix.py --pipelines hlca_sc3s   # the main table
bash bench/run_threads.sh                           # thread counts
$PY bench/batch_control.py                          # K-Means with batches of 1,024
$PY analysis/analyze.py                             # tables in results/
$PY analysis/animate.py                             # animations, and the maps figures.py needs
$PY analysis/figures.py
```

The 20 main runs are in [`results/runs.csv`](results/runs.csv), with medians and ranges in
[`results/summary.csv`](results/summary.csv). The thread runs are in [`results/threads.csv`](results/threads.csv) and the
larger-batch runs in [`results/batch_control.csv`](results/batch_control.csv).

## Citation

> Hendren, C. (2026). *EMeansBenchmark* (version 0.1.0) [Software]. https://github.com/CalebHendren/EMeansBenchmark

```bibtex
@software{hendren_emeansbenchmark_2026,
  author  = {Hendren, Caleb},
  title   = {{EMeansBenchmark}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/CalebHendren/EMeansBenchmark}
}
```

GitHub's "Cite this repository" button gives the same reference from [`CITATION.cff`](CITATION.cff). Please also cite the
work it builds on:

- **E-Means:** Bessa, S., Mazaré, P.-E., Szilvasy, G., et al. (2026). e-means: outperforming k-means (in one-tenth the epochs).
  [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)
- **SC3s:** Quah, F. X., & Hemberg, M. (2022). SC3s: efficient scaling of single cell consensus clustering to millions of
  cells. *BMC Bioinformatics*, 23, 536. [doi:10.1186/s12859-022-05085-z](https://doi.org/10.1186/s12859-022-05085-z)
- **Human Lung Cell Atlas:** Sikkema, L., et al. (2023). An integrated cell atlas of the lung in health and disease. *Nature
  Medicine*, 29, 1563-1577. [doi:10.1038/s41591-023-02327-2](https://doi.org/10.1038/s41591-023-02327-2)

## License

The code is under the [MIT License](LICENSE). The atlas data is not included here. It is published on CELLxGENE under CC BY 4.0.

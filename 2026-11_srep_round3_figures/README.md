# 2026-11_srep_round3_figures

The figures for the round-3 revision of Scientific Reports submission c2393356, built on 25 Nov 2026.

## What to upload

Upload `overleaf/figures/` to Overleaf as the project's `figures/` folder. Every `\includegraphics` path in the revised LaTeX points into it. The paths are listed in `MANUSCRIPT_EDITS_ROUND3.md`, Section 4.4.0b.

```
overleaf/figures/
  unchanged_30sep/   byte-for-byte copies of the 30 Sep figures (same pictures, new paths)
  new_round3/        three figures drawn for round 3, PNG for the LaTeX and PDF for the separate upload
_reviewed_not_used/  images reviewed and rejected; do not upload
code/                make_round3_figures.py, which rebuilds everything above
FIGURE_MANIFEST.csv  every file, its LaTeX label, status, source and MD5
```

## The three new figures

| File | LaTeX label | What it shows |
|---|---|---|
| `new_round3/fig_null_perclass_19rep` | `fig:null_perclass` | Replaces the 5-replicate figure. It has two new panels showing all 19 permuted-label pipelines falling below the constant and metadata floors (the known-answer check), plus per-class F1 against 19 replicates. |
| `new_round3/fig_partition_seed_spread` | `fig:partition_seed_spread` | Restricted cohort: nine objectives on five regenerated partitions, five seeds for WCE and FA-FL, and the published result. Replaces `fig:variance` in the main text. |
| `new_round3/fig_age_confound_composition` | `fig:age_confound` | Registered analysis t21: the full cohort's accuracy drop comes from who is tested, not from what the model was trained on. Supplementary only. |

## Rebuild

From the `Alzheimers` folder, with the `alzheimers` env active:

```
python 2026-11_srep_round3_figures/code/make_round3_figures.py
```

It takes about a minute on CPU. It reads only existing analysis outputs and writes only inside this folder. It stops with a message if any number disagrees with the evidence register: the B17 null statistics, the constant and metadata floors, the 6 of 45 exceptions, the partition and seed SDs, and the t21 differences.

Originals were copied, never moved. They are still in `sept_images/figures/`, `2026-10_srep_round3_split_seed_variability/analysis/outputs/` and `2026-09_instrumented_arms/analysis/outputs/`.

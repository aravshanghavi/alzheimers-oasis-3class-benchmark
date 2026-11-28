#!/usr/bin/env python3
"""P4. Separate the sources of variability (round-3 request, Steps 2 to 4).

CPU only, a few minutes.

    python analysis/r10_variability.py                    # primary cohort
    python analysis/r10_variability.py --cohort full      # Option C

Works with whatever has finished. Every table states its coverage, and any
(arm, partition) or (arm, seed) set without all five folds is left out and
listed, never partially pooled.

TABLES (analysis/outputs/r10_<cohort>_*.csv, summary R10_SUMMARY_<cohort>.md)
  runs          every run: image- and participant-level accuracy, macro-F1,
                balanced accuracy, per-class recall; recomputed from
                predictions_test.npz and checked against metrics.json
  pooled        one row per (source, arm, partition, seed): the five folds
                pooled so each participant contributes one prediction
  variability   per arm, metric and unit, the sources kept apart:
                  A  published partition P0, seed 42: SD across the 5 folds
                  B  5 regenerated partitions, seed 42: SD of the pooled value
                     across repetitions (every repetition tests every participant,
                     so this isolates WHO TRAINED and how folds were drawn)
                  C  5 regenerated partitions: SD across all 25 folds
                  D  P0, 5 seeds: SD of the pooled value across seeds
                     (test participants AND training participants held fixed)
                  E  P0, 5 seeds: SD across seeds within each fold (mean, min, max)
                  F  noise floor: same seed run twice (fold 0)
                with chi-square 95% intervals on every SD from 5 values, and an
                F-interval on the B/D variance ratio
  paired        each arm minus WCE and FA_FL minus each arm, per repetition:
                mean, SD, sign count, plus a Nadeau-Bengio corrected t over the 25
                fold-level differences (descriptive)
  ranks         per-repetition rank of each arm; Kendall's W across repetitions
  constant      per repetition: accuracy minus always-CDR-0, participant
                bootstrap 95% interval; count of repetitions excluding zero
  p0_position   where the published partition's pooled value falls among the
                regenerated partitions
  cdr_ge1       CDR >= 1 sensitivity per repetition; participants wrong in every
                repetition, per arm and for all arms together
  gamma         FA-FL effective exponent per partition (mechanism check)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlib as R  # noqa: E402

METRICS = [("pt_accuracy", "participant", "accuracy (%)"),
           ("pt_macro_f1", "participant", "macro-F1"),
           ("pt_balanced_accuracy", "participant", "balanced accuracy (%)"),
           ("img_accuracy", "image", "accuracy (%)"),
           ("img_macro_f1", "image", "macro-F1"),
           ("img_balanced_accuracy", "image", "balanced accuracy (%)")]


def _sd(x) -> float:
    x = np.asarray(x, float)
    return float(x.std(ddof=1)) if len(x) >= 2 else float("nan")


def build_pooled(runs: pd.DataFrame, n_expected: int) -> (pd.DataFrame, List[str]):
    rows, skipped, preds = [], [], {}
    for key, g in runs.groupby(["source", "arm", "partition", "init_seed", "arch"]):
        if key[0] == "REPLICATE":            # fold-0 noise-floor runs, never pooled
            continue
        if sorted(g.fold.tolist()) != [0, 1, 2, 3, 4]:
            skipped.append(f"{key}: folds {sorted(g.fold.tolist())}")
            continue
        dirs = g.sort_values("fold").run_dir.tolist()
        pf = R.pooled(dirs, n_expected)
        m = R.metrics(pf["label"], pf["pred"])
        im = R.pooled_image_metrics(dirs)
        r = dict(zip(["source", "arm", "partition", "init_seed", "arch"], key))
        r.update({f"pt_{k}": v for k, v in m.items()})
        r.update({f"img_{k}": v for k, v in im.items()})
        rows.append(r)
        preds[key] = pf
    return pd.DataFrame(rows), skipped, preds


def variability(runs, pooled, floor) -> pd.DataFrame:
    rows = []
    eff = runs[runs.arch == "efficientnet_b0"]
    pl = pooled[pooled.arch == "efficientnet_b0"] if len(pooled) else pooled
    for arm in sorted(eff.arm.dropna().unique()):
        for col, unit, label in METRICS:
            base = {"arm": arm, "metric": label, "unit": unit}
            # A: published partition, per fold
            a = eff[(eff.source == "published") & (eff.arm == arm) & (eff.partition == "P0")
                    & (eff.init_seed == 42)]
            if a.fold.nunique() == 5:
                rows.append({**base, "row": "A  P0 published, seed 42, across folds", "n": 5,
                             "mean": a[col].mean(), "sd": _sd(a[col]),
                             **dict(zip(["sd_lo", "sd_hi"], R.sd_ci(_sd(a[col]), 5)))})
            # B, C: regenerated partitions
            if len(pl):
                b = pl[(pl.source == "P2") & (pl.arm == arm) & (pl.init_seed == 42)]
                if len(b) >= 2:
                    rows.append({**base, "row": "B  regenerated partitions, pooled, across repetitions",
                                 "n": len(b), "mean": b[col].mean(), "sd": _sd(b[col]),
                                 "min": b[col].min(), "max": b[col].max(),
                                 **dict(zip(["sd_lo", "sd_hi"], R.sd_ci(_sd(b[col]), len(b))))})
                c = eff[(eff.source == "P2") & (eff.arm == arm) & (eff.partition.isin(b.partition))]
                if len(c) >= 2:
                    rows.append({**base, "row": "C  regenerated partitions, across all folds",
                                 "n": len(c), "mean": c[col].mean(), "sd": _sd(c[col])})
                d = pl[(pl.source == "P3") & (pl.arm == arm) & (pl.partition == "P0")]
                if len(d) >= 2:
                    rows.append({**base, "row": "D  P0, pooled, across init seeds", "n": len(d),
                                 "mean": d[col].mean(), "sd": _sd(d[col]),
                                 "min": d[col].min(), "max": d[col].max(),
                                 **dict(zip(["sd_lo", "sd_hi"], R.sd_ci(_sd(d[col]), len(d))))})
                    if len(b) >= 2:
                        rr, lo, hi = R.var_ratio_ci(_sd(b[col]) ** 2, len(b), _sd(d[col]) ** 2, len(d))
                        rows.append({**base, "row": "B/D  variance ratio, partitions over seeds",
                                     "n": len(b), "mean": rr, "sd_lo": lo, "sd_hi": hi})
            e = eff[(eff.source == "P3") & (eff.arm == arm) & (eff.partition == "P0")]
            per_fold = [_sd(g[col]) for _, g in e.groupby("fold") if g.init_seed.nunique() >= 2]
            if per_fold:
                rows.append({**base, "row": "E  P0, across init seeds within a fold (mean of folds)",
                             "n": len(per_fold), "mean": float(np.mean(per_fold)), "sd": float("nan"),
                             "min": float(np.min(per_fold)), "max": float(np.max(per_fold))})
            fl = floor.get(arm, {}).get(col)
            if fl is not None:
                rows.append({**base, "row": "F  noise floor, same seed rerun (|difference|, fold 0)",
                             "n": 2, "mean": fl})
    return pd.DataFrame(rows)


def paired(runs, pooled) -> pd.DataFrame:
    rows = []
    p2 = pooled[(pooled.source == "P2") & (pooled.arch == "efficientnet_b0")] if len(pooled) else pooled
    if not len(p2):
        return pd.DataFrame()
    arms = list(p2.arm.unique())
    folds = runs[(runs.source == "P2")]
    ratio = float((folds.n_test_participants / folds.n_train_participants).dropna().mean()) \
        if len(folds) else 0.25
    pairs = [(a, "WCE") for a in arms if a != "WCE"] + \
            [("FA_FL", b) for b in arms if b not in ("FA_FL", "WCE")]
    for a, b in pairs:
        for col, unit, label in METRICS[:3]:
            A = p2[p2.arm == a].set_index("partition")[col]
            B = p2[p2.arm == b].set_index("partition")[col]
            common = A.index.intersection(B.index)
            if len(common) < 2:
                continue
            d = (A[common] - B[common]).to_numpy()
            fa = folds[folds.arm == a].set_index(["partition", "fold"])[col]
            fb = folds[folds.arm == b].set_index(["partition", "fold"])[col]
            fc = fa.index.intersection(fb.index)
            nb = R.nadeau_bengio((fa[fc] - fb[fc]).to_numpy(), ratio)
            rows.append({"a": a, "b": b, "metric": label, "unit": unit, "repetitions": len(common),
                         "mean_diff": float(d.mean()), "sd_diff": _sd(d), "min_diff": float(d.min()),
                         "max_diff": float(d.max()), "n_a_better": int((d > 0).sum()),
                         "n_b_better": int((d < 0).sum()), "nb_folds": nb["J"], "nb_t": nb["t"],
                         "nb_p_descriptive": nb["p"], "test_train_ratio": ratio})
    return pd.DataFrame(rows)


def ranks(pooled) -> (pd.DataFrame, Dict[str, float]):
    p2 = pooled[(pooled.source == "P2") & (pooled.arch == "efficientnet_b0")] if len(pooled) else pooled
    out, w = [], {}
    if not len(p2):
        return pd.DataFrame(), w
    for col, unit, label in METRICS[:3]:
        piv = p2.pivot_table(index="partition", columns="arm", values=col)
        piv = piv.dropna(axis=0, how="any")
        if piv.shape[0] < 2 or piv.shape[1] < 2:
            continue
        rk = piv.rank(axis=1, ascending=False, method="average")
        w[label] = R.kendall_w(rk.to_numpy())
        for part, r in rk.iterrows():
            for arm, v in r.items():
                out.append({"metric": label, "partition": part, "arm": arm, "rank": v,
                            "value": piv.loc[part, arm]})
    return pd.DataFrame(out), w


def constant(preds) -> pd.DataFrame:
    rows = []
    for (source, arm, part, seed, arch), pf in preds.items():
        if source not in ("P2", "published", "P3"):
            continue
        obs, lo, hi = R.bootstrap_diff_vs_constant(pf)
        rows.append({"source": source, "arm": arm, "partition": part, "init_seed": seed, "arch": arch,
                     "acc_minus_constant_pp": obs, "lo": lo, "hi": hi, "excludes_zero": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


def p0_position(pooled) -> pd.DataFrame:
    rows = []
    if not len(pooled):
        return pd.DataFrame()
    eff = pooled[pooled.arch == "efficientnet_b0"]
    for arm in eff.arm.unique():
        p0 = eff[(eff.source == "published") & (eff.arm == arm) & (eff.partition == "P0")]
        rep = eff[(eff.source == "P2") & (eff.arm == arm)]
        if p0.empty or rep.empty:
            continue
        for col, unit, label in METRICS[:3]:
            v = float(p0[col].iloc[0])
            vals = rep[col].to_numpy()
            rows.append({"arm": arm, "metric": label, "P0_published": v, "repetitions": len(vals),
                         "rep_min": vals.min(), "rep_max": vals.max(), "rep_mean": vals.mean(),
                         "n_reps_above_P0": int((vals > v).sum()), "n_reps_below_P0": int((vals < v).sum()),
                         "P0_outside_range": bool(v > vals.max() or v < vals.min())})
    return pd.DataFrame(rows)


def cdr_ge1(preds) -> (pd.DataFrame, pd.DataFrame):
    rows, wrong = [], {}
    for (source, arm, part, seed, arch), pf in preds.items():
        if arch != "efficientnet_b0":
            continue
        sev = pf[pf.label == 2]
        rows.append({"source": source, "arm": arm, "partition": part, "init_seed": seed,
                     "cdr_ge1_found": int((sev.pred == 2).sum()), "cdr_ge1_total": int(len(sev)),
                     "cdr05_found": int(((pf.label == 1) & (pf.pred == 1)).sum()),
                     "cdr05_total": int((pf.label == 1).sum())})
        if source == "P2":
            for pid, ok in zip(pf.participant_id, pf.pred == pf.label):
                wrong.setdefault((arm, pid), []).append(not ok)
    per = []
    if wrong:
        df = pd.DataFrame([{"arm": a, "participant_id": p, "n_reps": len(v), "n_wrong": sum(v)}
                           for (a, p), v in wrong.items()])
        for arm, g in df.groupby("arm"):
            n = g.n_reps.max()
            per.append({"arm": arm, "repetitions": int(n),
                        "always_wrong": int((g.n_wrong == g.n_reps).sum()),
                        "never_wrong": int((g.n_wrong == 0).sum()),
                        "sometimes_wrong": int(((g.n_wrong > 0) & (g.n_wrong < g.n_reps)).sum())})
        allw = (df.n_wrong == df.n_reps).groupby(df.participant_id).all()
        per.append({"arm": "ALL ARMS", "repetitions": int(df.n_reps.max()),
                    "always_wrong": int(allw.sum()), "never_wrong": None, "sometimes_wrong": None})
    return pd.DataFrame(rows), pd.DataFrame(per)


def noise_floor(runs) -> Dict[str, Dict[str, float]]:
    out = {}
    for arm in ("WCE", "FA_FL"):
        a = runs[(runs.source == "P3") & (runs.arm == arm) & (runs.partition == "P0") & (runs.fold == 0)
                 & (runs.init_seed == 42)]
        b = runs[(runs.source == "REPLICATE") & (runs.arm == arm) & (runs.fold == 0)]
        if len(a) and len(b):
            out[arm] = {c: abs(float(a[c].iloc[0]) - float(b[c].iloc[0])) for c, _, _ in METRICS}
    return out


def figure(pooled, cohort):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    eff = pooled[pooled.arch == "efficientnet_b0"]
    arms = [a for a in R.__dict__.get("ARM_ORDER", []) if a in set(eff.arm)] or sorted(eff.arm.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (col, lab) in zip(axes, [("pt_macro_f1", "participant macro-F1"),
                                     ("pt_accuracy", "participant accuracy (%)")]):
        for i, arm in enumerate(arms):
            p2 = eff[(eff.source == "P2") & (eff.arm == arm)][col]
            p3 = eff[(eff.source == "P3") & (eff.arm == arm)][col]
            p0 = eff[(eff.source == "published") & (eff.arm == arm)][col]
            ax.scatter(np.full(len(p2), i - 0.15), p2, s=18, color="#1f77b4",
                       label="regenerated partition" if i == 0 else None)
            ax.scatter(np.full(len(p3), i + 0.15), p3, s=18, marker="s", color="#ff7f0e",
                       label="init seed, P0" if i == 0 else None)
            ax.scatter(np.full(len(p0), i), p0, s=60, marker="*", color="black",
                       label="published (P0, seed 42)" if i == 0 else None)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=45, ha="right")
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{cohort}: pooled participant-level value per repetition and per seed")
    fig.tight_layout()
    path = R.OUT / f"r10_{cohort}_strip.png"
    fig.savefig(path, dpi=150)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["age60_cdr", "full"], default="age60_cdr")
    args = ap.parse_args()
    from src.arms import ARMS as _ARMS
    R.ARM_ORDER = list(_ARMS)
    cohort, n_exp = args.cohort, R.EXPECTED_N[args.cohort]
    runs = R.all_runs(cohort)
    if runs.empty:
        print(f"no runs found for {cohort}")
        return 1
    mets = pd.DataFrame([R.run_metrics(d) for d in runs.run_dir])
    runs = pd.concat([runs.reset_index(drop=True), mets], axis=1)
    pooled, skipped, preds = build_pooled(runs, n_exp)
    floor = noise_floor(runs)
    var = variability(runs, pooled, floor)
    pair = paired(runs, pooled)
    rk, w = ranks(pooled)
    const = constant(preds)
    pos = p0_position(pooled)
    sev, consist = cdr_ge1(preds)
    gamma = (runs[(runs.arm == "FA_FL") & runs.effective_gamma.notna()]
             .groupby(["source", "partition", "init_seed"])["effective_gamma"].agg(["mean", "min", "max"])
             .reset_index())

    R.OUT.mkdir(parents=True, exist_ok=True)
    pre = R.OUT / f"r10_{cohort}"
    for name, d in [("runs", runs.drop(columns=["run_dir"])), ("pooled", pooled), ("variability", var),
                    ("paired", pair), ("ranks", rk), ("constant", const), ("p0_position", pos),
                    ("cdr_ge1", sev), ("consistency", consist), ("gamma", gamma)]:
        d.to_csv(f"{pre}_{name}.csv", index=False)
    fig = figure(pooled, cohort) if len(pooled) else None

    cov = runs.groupby(["source", "arm"]).agg(runs=("run_id", "size"),
                                              partitions=("partition", "nunique"),
                                              seeds=("init_seed", "nunique")).reset_index()
    L = [f"# R10 variability, {cohort}", "",
         f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from {len(runs)} runs. "
         f"Participant-level unless a row says image. SDs use ddof = 1. Intervals on SDs are "
         f"chi-square 95% intervals and are wide by construction with five values.", "",
         "## Coverage", "", R.md(cov), ""]
    if skipped:
        L += ["Incomplete sets left out (not pooled):", ""] + [f"- {s}" for s in skipped] + [""]
    L += ["## Sources of variability (macro-F1 and accuracy, participant level)", "",
          "Rows: A published partition across folds (training AND test participants change); "
          "B regenerated partitions, pooled per repetition (every participant tested once in every "
          "repetition, so only the training composition and fold drawing change); C regenerated "
          "partitions across all folds; D fixed partition P0 across initialisation seeds (training and "
          "test participants fixed); E within-fold spread across seeds; F same-seed rerun. These are "
          "different quantities and are not interchangeable.", ""]
    show = var[var.unit == "participant"] if len(var) else var
    if len(show):
        L += [R.md(show[["arm", "metric", "row", "n", "mean", "sd", "sd_lo", "sd_hi"]
                         + [c for c in ("min", "max") if c in show.columns]], 4), ""]
    if len(pair):
        L += ["## Paired differences across regenerated partitions", "",
              "n_a_better counts repetitions in which the first arm scored higher. The Nadeau-Bengio "
              "t uses the 25 fold-level differences with the corrected variance and is descriptive.", "",
              R.md(pair[pair.unit == "participant"]), ""]
    if w:
        L += ["## Rank agreement across repetitions", ""] + \
             [f"- Kendall's W, {k}: {v:.3f} (1 = identical ranking in every repetition)" for k, v in w.items()] + [""]
    if len(const):
        s = const[const.source == "P2"].groupby("arm").agg(
            repetitions=("partition", "nunique"), mean_pp=("acc_minus_constant_pp", "mean"),
            reps_excluding_zero=("excludes_zero", "sum")).reset_index()
        L += ["## Accuracy against always predicting CDR 0, per repetition", "", R.md(s, 2), ""]
    if len(pos):
        L += ["## Was the published partition typical?", "", R.md(pos), ""]
    if len(consist):
        L += ["## Participants misclassified in every repetition", "", R.md(consist, 0), ""]
    if len(gamma):
        L += ["## FA-FL effective exponent by partition", "", R.md(gamma), ""]
    if fig:
        L += [f"Figure: {fig.name}", ""]
    L += ["## What these numbers can and cannot support", "",
          "- B and D come from five values each. A difference between them smaller than their "
          "intervals is not evidence of a difference.",
          "- The SD across regenerated partitions is NOT a standard error of performance on new "
          "patients: every repetition reuses the same participants.",
          "- Conclusions hold for this dataset (Kaggle OASIS-1 derivative), this architecture and this "
          "training protocol only."]
    (R.OUT / f"R10_SUMMARY_{cohort}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

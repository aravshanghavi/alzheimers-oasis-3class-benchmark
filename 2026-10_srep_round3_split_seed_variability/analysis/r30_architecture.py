#!/usr/bin/env python3
"""P6 read-out (extra, Reviewer 1 round 3, first point). CPU only.

    python analysis/r30_architecture.py

ResNet-50 (exp24) against EfficientNet-B0 on the primary cohort, partition P0,
seed 42, for every arm with all five folds in both. EfficientNet-B0 values come
from the published runs (exp10-exp15), the numbers in the manuscript.

Reports, per arm and backbone: pooled participant accuracy, macro-F1, balanced
accuracy, CDR >= 1 found; accuracy minus always-CDR-0 with a participant
bootstrap interval; and the paired participant-bootstrap difference
(ResNet-50 minus EfficientNet-B0) in accuracy and macro-F1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlib as R  # noqa: E402


def paired_boot(a: pd.DataFrame, b: pd.DataFrame, n_boot=2000, seed=20261013):
    m = a.merge(b, on="participant_id", suffixes=("_a", "_b"))
    y = m["label_a"].to_numpy()
    pa, pb = m["pred_a"].to_numpy(), m["pred_b"].to_numpy()
    rng = np.random.default_rng(seed)
    obs_acc = 100 * ((pa == y).mean() - (pb == y).mean())
    obs_f1 = R.metrics(y, pa)["macro_f1"] - R.metrics(y, pb)["macro_f1"]
    da, df = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        da[i] = 100 * ((pa[j] == y[j]).mean() - (pb[j] == y[j]).mean())
        df[i] = R.metrics(y[j], pa[j])["macro_f1"] - R.metrics(y[j], pb[j])["macro_f1"]
    return (obs_acc, np.percentile(da, 2.5), np.percentile(da, 97.5),
            obs_f1, np.percentile(df, 2.5), np.percentile(df, 97.5))


def main() -> int:
    runs = R.all_runs("age60_cdr")
    runs = runs[(runs.partition == "P0") & (runs.init_seed == 42)
                & (((runs.source == "published") & (runs.arch == "efficientnet_b0"))
                   | ((runs.source == "ARCH") & (runs.arch != "efficientnet_b0")))]
    rows, pairs = [], []
    pooled = {}
    for (src, arm, arch), g in runs.groupby(["source", "arm", "arch"]):
        if sorted(g.fold) != [0, 1, 2, 3, 4]:
            continue
        pf = R.pooled(g.sort_values("fold").run_dir.tolist(), R.EXPECTED_N["age60_cdr"])
        pooled[(arm, arch)] = pf
        m = R.metrics(pf["label"], pf["pred"])
        obs, lo, hi = R.bootstrap_diff_vs_constant(pf)
        rows.append({"arm": arm, "arch": arch, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "balanced_accuracy": m["balanced_accuracy"],
                     "cdr_ge1_found": f"{m['tp_c2']} of {m['n_c2']}",
                     "acc_minus_constant_pp": obs, "lo": lo, "hi": hi,
                     "median_run_seconds": float(g.duration_s.median())})
    for arm in sorted({a for a, _ in pooled}):
        archs = [x for (a, x) in pooled if a == arm]
        if "efficientnet_b0" in archs:
            for other in [x for x in archs if x != "efficientnet_b0"]:
                r = paired_boot(pooled[(arm, other)], pooled[(arm, "efficientnet_b0")])
                pairs.append({"arm": arm, "comparison": f"{other} minus efficientnet_b0",
                              "acc_diff_pp": r[0], "acc_lo": r[1], "acc_hi": r[2],
                              "macro_f1_diff": r[3], "f1_lo": r[4], "f1_hi": r[5]})
    t, p = pd.DataFrame(rows), pd.DataFrame(pairs)
    R.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(R.OUT / "r30_architecture.csv", index=False)
    p.to_csv(R.OUT / "r30_architecture_paired.csv", index=False)
    lines = ["# R30 second architecture (primary cohort, P0, seed 42)", "",
             "Hyperparameters were carried over from EfficientNet-B0 and not re-tuned for ResNet-50.", "",
             R.md(t, 4), "", "## Paired participant bootstrap (2000 resamples, nominal 95%)", "", R.md(p, 4)]
    (R.OUT / "R30_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if len(t) else 1


if __name__ == "__main__":
    raise SystemExit(main())

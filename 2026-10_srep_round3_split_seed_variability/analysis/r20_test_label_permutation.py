#!/usr/bin/env python3
"""P5a (extra, Reviewer 1 round 3, fourth point). CPU only, about a minute.

    python analysis/r20_test_label_permutation.py

Reviewer 1 objects that five retrained permuted-label replicates cap the
permutation p-value at 1/6. This script adds a DIFFERENT and much cheaper test
that is not capped: it keeps every model's pooled out-of-fold participant
predictions fixed and permutes the TRUE labels across participants 9,999 times.

What it tests: whether the predictions carry information about the labels at
all (H0: predictions independent of labels). Each prediction was made on a
participant the model never trained on, so the test is valid for that question.

What it does NOT test: how much apparent signal the training pipeline itself
manufactures (early stopping and checkpoint selection on validation data). Only
the retrained null (exp14, 2026-09_permutation_null) addresses that. The two
answer different questions and must be reported as such.

p = (1 + number of permutations with statistic >= observed) / (B + 1).
Statistics: accuracy, macro-F1, CDR >= 1 F1 (participant level).
Runs on the published P0 runs, and on every regenerated partition if present.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlib as R  # noqa: E402


def _stats(y, yhat):
    """Accuracy, macro-F1 and CDR >= 1 F1 from a numpy confusion matrix.
    9,999 permutations x every pooled set is too slow through sklearn.metrics;
    main() checks this against R.metrics (sklearn) on the observed labels."""
    cm = np.bincount(3 * y + yhat, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return np.array([100.0 * tp.sum() / cm.sum(), f1.mean(), f1[2]])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["age60_cdr", "full"], default="age60_cdr")
    ap.add_argument("--b", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=20261013)
    args = ap.parse_args()
    runs = R.all_runs(args.cohort)
    runs = runs[runs.source.isin(["published", "P2"]) & (runs.arch == "efficientnet_b0")
                & (runs.init_seed == 42)]
    rows = []
    rng = np.random.default_rng(args.seed)
    for (src, arm, part), g in runs.groupby(["source", "arm", "partition"]):
        if sorted(g.fold) != [0, 1, 2, 3, 4]:
            continue
        pf = R.pooled(g.sort_values("fold").run_dir.tolist(), R.EXPECTED_N[args.cohort])
        y, yh = pf["label"].to_numpy(), pf["pred"].to_numpy()
        obs = _stats(y, yh)
        ref = R.metrics(y, yh)
        assert np.allclose(obs, [ref["accuracy"], ref["macro_f1"], ref["f1_c2"]], atol=1e-9)
        ge = np.zeros(3, dtype=np.int64)
        for _ in range(args.b):
            ge += _stats(rng.permutation(y), yh) >= obs - 1e-12
        p = (1 + ge) / (args.b + 1)
        rows.append({"source": src, "arm": arm, "partition": part,
                     "accuracy": obs[0], "p_accuracy": p[0], "macro_f1": obs[1], "p_macro_f1": p[1],
                     "f1_cdr_ge1": obs[2], "p_f1_cdr_ge1": p[2], "B": args.b,
                     "p_floor": 1 / (args.b + 1)})
    df = pd.DataFrame(rows)
    R.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(R.OUT / f"r20_{args.cohort}_test_label_permutation.csv", index=False)
    lines = [f"# R20 test-label permutation, {args.cohort}", "",
             f"B = {args.b}; p floor {1 / (args.b + 1):.5f}. Predictions fixed, true labels permuted "
             "across participants. Tests association between out-of-fold predictions and labels; does NOT "
             "replace the retrained-pipeline null.", "", R.md(df, 4)]
    (R.OUT / f"R20_SUMMARY_{args.cohort}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if len(df) else 1


if __name__ == "__main__":
    raise SystemExit(main())

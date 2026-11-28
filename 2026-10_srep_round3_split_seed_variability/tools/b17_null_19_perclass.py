#!/usr/bin/env python3
"""Round 3, manuscript support: the permuted-label null with all 19 replicates, per class.

The submitted manuscript (Section "What the Networks Do Learn", Figure null_perclass)
reports each restricted-cohort arm against FIVE retrained permuted-label replicates.
Fourteen more replicates now exist (seeds 6 to 19). This script recomputes the same
comparison with all 19, using the exact functions that produced the published numbers
(2026-09_instrumented_arms/analysis/a23_protocol_audit.py: null_replicates and its
participant aggregation), so the only thing that changes is the number of replicates.

Arm values are NOT recomputed: they are read from the published table
t23_protocol_audit_long.csv (requirement R2, restricted cohort, participant level).
As a check, the five-replicate statistics are recomputed here from seeds 1 to 5 and
compared with that table; any mismatch stops the script.

Read-only on every other tree. Writes analysis/outputs/B17_NULL_19_PERCLASS.md (and .csv)
in this folder.

Usage, from the 2026-10 folder with the alzheimers env active:
    python tools/b17_null_19_perclass.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
ARMS_TREE = PARENT / "2026-09_instrumented_arms"
NULL_TREE = PARENT / "2026-09_permutation_null"
T23 = ARMS_TREE / "analysis" / "outputs" / "t23_protocol_audit_long.csv"
OUT = ROOT / "analysis" / "outputs"
QUANTITIES = ["macro_f1", "f1_NonDem", "f1_VeryMild", "f1_Dem"]
LABEL = {"macro_f1": "macro-F1", "f1_NonDem": "F1 CDR 0", "f1_VeryMild": "F1 CDR 0.5",
         "f1_Dem": "F1 CDR >= 1"}
TOL = 1e-6


def stats(nv: np.ndarray, v: float) -> dict:
    n = len(nv)
    mean, sd = float(nv.mean()), float(nv.std(ddof=1))
    ge = int((nv >= v).sum())
    return {"n_rep": n, "null_mean": mean, "null_sd": sd, "null_min": float(nv.min()),
            "null_max": float(nv.max()), "z": (v - mean) / sd if sd > 0 else float("nan"),
            "null_ge_arm": ge, "p_perm": (1 + ge) / (1 + n), "p_floor": 1 / (1 + n),
            "outside_range": bool(v > nv.max())}


def main() -> int:
    for p in (ARMS_TREE, NULL_TREE, T23):
        if not p.exists():
            sys.exit(f"STOP: {p} not found")
    sys.path.insert(0, str(ARMS_TREE))
    import analysis.a23_protocol_audit as a23  # the published implementation

    null, excluded, n_runs = a23.null_replicates(NULL_TREE)
    null = null[null["unit"] == "participant"].sort_values("perm_seed")
    seeds = sorted(null["perm_seed"].unique().tolist())
    if seeds != list(range(1, 20)):
        sys.exit(f"STOP: expected seeds 1-19 with 5 folds each, got {seeds}; excluded {excluded}")

    rows = [r for r in csv.DictReader(open(T23, encoding="utf-8"))
            if r["requirement"] == "R2" and r["cohort"] == "restricted" and r["unit"] == "participant"]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    pub = {(r["arm"], r["metric"]): r for r in rows}

    # check: seeds 1-5 must reproduce the published five-replicate table exactly
    five = null[null["perm_seed"] <= 5]
    for arm in arms:
        for q in QUANTITIES:
            r = pub[(arm, q)]
            s = stats(five[q].to_numpy(float), float(r["arm_value"]))
            # arm_value is stored to 6 decimals, so z can differ by up to ~1e-5 from rounding alone
            for k_pub, k_new, tol in (("reference_value", "null_mean", TOL), ("null_sd", "null_sd", TOL),
                                      ("null_max", "null_max", TOL), ("z_against_null_sd", "z", 1e-4)):
                if abs(float(r[k_pub]) - s[k_new]) > tol:
                    sys.exit(f"STOP: 5-replicate check failed for {arm} {q} {k_pub}: "
                             f"published {r[k_pub]} vs recomputed {s[k_new]}")

    out_rows = []
    for arm in arms:
        for q in QUANTITIES:
            v = float(pub[(arm, q)]["arm_value"])
            s5 = stats(five[q].to_numpy(float), v)
            s19 = stats(null[q].to_numpy(float), v)
            out_rows.append({"arm": arm, "metric": LABEL[q], "arm_value": v,
                             **{f"{k}_5": s5[k] for k in ("null_mean", "null_sd", "null_max", "z", "p_perm")},
                             **{f"{k}_19": s19[k] for k in s19}})

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "B17_NULL_19_PERCLASS.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader(); w.writerows(out_rows)

    L = ["# B17: permuted-label null, 19 replicates, restricted cohort, participant level", "",
         f"Null runs used: {n_runs} ({len(seeds)} seeds x 5 folds). Arm values from {T23.name}.",
         "Check passed: seeds 1-5 reproduce the published five-replicate mean, SD, max and z exactly.", "",
         "z = (arm - null mean) / null SD (ddof 1). p = (1 + replicates >= arm) / (1 + replicates); "
         "floor 0.05 with 19.", "",
         "```",
         f"{'arm':<16}{'metric':<13}{'arm':>8}{'z (5)':>8}{'z (19)':>8}{'null max':>10}{'>= arm':>8}{'p (19)':>8}  outside all 19"]
    for r in out_rows:
        L.append(f"{r['arm']:<16}{r['metric']:<13}{r['arm_value']:>8.4f}{r['z_5']:>8.2f}{r['z_19']:>8.2f}"
                 f"{r['null_max_19']:>10.4f}{r['null_ge_arm_19']:>8d}{r['p_perm_19']:>8.3f}  {r['outside_range_19']}")
    L.append("```")
    L += ["", "Null distribution, 19 replicates:", "```"]
    for q in QUANTITIES:
        nv = null[q].to_numpy(float)
        L.append(f"{LABEL[q]:<13} mean {nv.mean():.4f}  SD {nv.std(ddof=1):.4f}  min {nv.min():.4f}  max {nv.max():.4f}")
    nv = null["accuracy"].to_numpy(float)
    L.append(f"{'accuracy %':<13} mean {nv.mean():.2f}  SD {nv.std(ddof=1):.2f}  min {nv.min():.2f}  max {nv.max():.2f}")
    L.append("```")
    if excluded:
        L += ["", "Excluded null directories:"] + [f"  {a}: {b}" for a, b in excluded]
    text = "\n".join(L) + "\n"
    (OUT / "B17_NULL_19_PERCLASS.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

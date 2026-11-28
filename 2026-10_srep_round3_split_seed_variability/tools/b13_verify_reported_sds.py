#!/usr/bin/env python3
"""Part B, items 13 and 14: re-derive the three standard deviations printed in the
submitted manuscript (main.tex, Robustness section and Implications) from the saved runs.

  3.13  "mean standard deviation" of image-level test accuracy across the five
        participant-grouped folds, full cohort, init seed 42
        (2026-08 exp01, exp02, exp07, exp08: seven objectives x five folds)
  0.63  SD of image-level test accuracy across five initialisation seeds, FA-FL, fold 0 (exp03)
  0.56  the same for weighted cross-entropy

Read-only. Standard library only. Every accuracy is recomputed from the run's saved
test confusion matrix and cross-checked against the number the run itself stored.
Nothing is picked silently: duplicate runs, missing folds or a stored value that
disagrees with the confusion matrix stop the script.

Usage, from the 2026-10 folder with the alzheimers env active:
    python tools/b13_verify_reported_sds.py
Writes analysis/outputs/B13_REPORTED_SDS.md and prints the same text.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TREE = ROOT.parent / "2026-08_srep_revision_participant_level"
FOLD_EXPS = ["exp01_main_sweep", "exp02_class_balanced", "exp07_focal_gamma137", "exp08_focal_gamma200"]
INIT_EXP = "exp03_init_variance"
INIT_SEEDS = {42, 88, 101, 256, 2024}
REPORTED = {"fold_mean_sd": 3.13, "init_sd_FA_FL": 0.63, "init_sd_WCE": 0.56}
TOL = 1e-3  # percentage points allowed between stored and recomputed accuracy


def arm_label(loss: dict) -> str:
    t, p = loss["type"], loss.get("params") or {}
    if t == "FocalLoss":
        return f"Focal g={p.get('gamma')}"
    if t == "ClassBalanced":
        return f"ClassBalanced b={p.get('beta')}"
    return t


def cm_accuracy(path: Path) -> tuple[float, int]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))[1:]
    m = [[int(float(v)) for v in r[1:]] for r in rows]
    total = sum(sum(r) for r in m)
    return 100.0 * sum(m[i][i] for i in range(len(m))) / total, total


def load(exp_dir: Path, log: list[str]) -> list[dict]:
    out = []
    for d in sorted((exp_dir / "outputs").glob("*/")):
        if not (d / "_COMPLETE").exists():
            log.append(f"  skipped (not COMPLETE): {d.name}")
            continue
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "COMPLETE":
            log.append(f"  skipped (manifest status {m.get('status')}): {d.name}")
            continue
        size = ((m.get("resolved_config") or {}).get("data") or {}).get("image_size")
        if size is not None and list(size) != [224, 224]:
            log.append(f"  skipped (image_size {size}, smoke run): {d.name}")
            continue
        acc, n_img = cm_accuracy(d / "confusion_matrix_test.csv")
        stored = (m.get("headline") or {}).get("test_accuracy")
        if stored is None or abs(stored - acc) > TOL:
            sys.exit(f"STOP: {d.name}: stored test_accuracy {stored} != confusion-matrix {acc:.4f}")
        out.append({"arm": arm_label(m["loss"]), "fold": m["split"]["fold"],
                    "init": m["init_seed"], "acc": acc, "n_img": n_img,
                    "code": m.get("code_fingerprint"), "run": d.name})
    return out


def sd_pair(xs: list[float]) -> tuple[float, float]:
    return st.stdev(xs), st.pstdev(xs)


def verdict(value: float, reported: float) -> str:
    return "MATCH" if round(value, 2) == reported else "no match"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=DEFAULT_TREE, help="2026-08 revision folder")
    a = ap.parse_args()
    exps = a.tree / "experiments"
    if not exps.is_dir():
        sys.exit(f"STOP: {exps} not found")

    log: list[str] = []
    L: list[str] = ["# B13/B14: the three reported standard deviations", "",
                    f"Source: {a.tree}", "Accuracy = image-level test accuracy recomputed from "
                    "confusion_matrix_test.csv; equals the stored value for every run (tolerance "
                    f"{TOL} points).", ""]

    # ---- 3.13: SD across the five folds, per objective ----
    runs = [r for e in FOLD_EXPS for r in load(exps / e, log)]
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_arm[r["arm"]].append(r)
    L += ["## Item 13: SD across the five folds (full cohort, init seed 42)", "", "```",
          f"{'objective':<24}{'n':>3}  {'folds':<11}{'mean':>8}{'SD ddof1':>10}{'SD ddof0':>10}  per-fold accuracy"]
    sd1, sd0 = {}, {}
    for arm in sorted(by_arm):
        rs = sorted(by_arm[arm], key=lambda r: r["fold"])
        folds = [r["fold"] for r in rs]
        if folds != [0, 1, 2, 3, 4] or {r["init"] for r in rs} != {42}:
            sys.exit(f"STOP: {arm}: folds {folds}, init seeds {sorted({r['init'] for r in rs})}; "
                     "expected exactly one seed-42 run per fold 0-4")
        xs = [r["acc"] for r in rs]
        sd1[arm], sd0[arm] = sd_pair(xs)
        L.append(f"{arm:<24}{len(xs):>3}  {str(folds):<11}{st.mean(xs):>8.2f}{sd1[arm]:>10.4f}"
                 f"{sd0[arm]:>10.4f}  " + " ".join(f"{x:.2f}" for x in xs))
    L.append("```")
    if len(by_arm) != 7:
        L.append(f"\nWARNING: {len(by_arm)} objectives found, the manuscript says seven.")

    cands = {
        "mean of 7 SDs, ddof=1": st.mean(sd1.values()),
        "mean of 7 SDs, ddof=0": st.mean(sd0.values()),
        "sqrt(mean of 7 variances), ddof=1": st.mean(v * v for v in sd1.values()) ** 0.5,
        "median of 7 SDs, ddof=1": st.median(sd1.values()),
        "mean of FA-FL and WCE SDs, ddof=1": st.mean([sd1["FA_FL"], sd1["WCE"]]),
    }
    L += ["", f"Candidates for the reported {REPORTED['fold_mean_sd']}:", "```"]
    for k, v in cands.items():
        L.append(f"{k:<40}{v:>8.4f}   {verdict(v, REPORTED['fold_mean_sd'])}")
    L.append("```")

    # ---- 0.63 / 0.56: SD across five initialisation seeds on fold 0 ----
    init_runs = load(exps / INIT_EXP, log)
    L += ["", "## Item 14: SD across five initialisation seeds (full cohort, fold 0)", "", "```",
          f"{'objective':<10}{'n':>3}  {'seeds':<26}{'SD ddof1':>10}{'SD ddof0':>10}{'reported':>10}  verdict"]
    init_sd = {}
    for arm in ("FA_FL", "WCE"):
        rs = sorted((r for r in init_runs if r["arm"] == arm), key=lambda r: r["init"])
        seeds = [r["init"] for r in rs]
        if set(seeds) != INIT_SEEDS or len(seeds) != 5 or {r["fold"] for r in rs} != {0}:
            sys.exit(f"STOP: exp03 {arm}: seeds {seeds}, folds {sorted({r['fold'] for r in rs})}")
        s1, s0 = sd_pair([r["acc"] for r in rs])
        init_sd[arm] = s1
        rep = REPORTED[f"init_sd_{arm}"]
        L.append(f"{arm:<10}{len(rs):>3}  {str(seeds):<26}{s1:>10.4f}{s0:>10.4f}{rep:>10}  {verdict(s1, rep)}")
        same = next(r for r in by_arm[arm] if r["fold"] == 0)
        twin = next(r for r in rs if r["init"] == 42)
        L.append(f"{'':<10}    seed 42 fold 0: exp01 {same['acc']:.4f}, exp03 {twin['acc']:.4f} "
                 f"(difference {twin['acc'] - same['acc']:+.4f}; two separate runs, same seed)")
    L.append("```")

    ratio = cands["mean of 7 SDs, ddof=1"] / st.mean(init_sd.values())
    L += ["", f"Fold-to-seed ratio as worded in Implications (mean fold SD / mean seed SD): {ratio:.2f}", ""]
    codes = sorted({r["code"] for r in runs + init_runs})
    L += [f"Code fingerprints of the runs used: {', '.join(map(str, codes))}",
          f"Runs used: {len(runs)} fold runs, {len(init_runs)} initialisation runs."]
    if log:
        L += ["", "Excluded directories:"] + log

    text = "\n".join(L) + "\n"
    out = ROOT / "analysis" / "outputs" / "B13_REPORTED_SDS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""P1 gate and noise floor. CPU only, seconds.

    python analysis/r01_gate_and_noise_floor.py                 # primary cohort
    python analysis/r01_gate_and_noise_floor.py --cohort full   # Option C

Needs, for WCE and FA_FL at partition P0, fold 0, seed 42:
  NEW   exp22 (or exp23) run in this tree
  REP   exp30 (or exp31) replicate in this tree (identical spec)
  OLD   the published run (exp10 in 2026-09_instrumented_arms, or exp01 in 2026-08)

Two comparisons per arm:
  NOISE FLOOR  NEW vs REP. Same code, same seed, same data. Any difference is
               run-to-run nondeterminism on this GPU.
  GATE         NEW vs OLD. Different code (this tree's runner reads folds from
               a file and builds the model through a factory). If the code change
               is bookkeeping only, NEW vs OLD is no larger than the floor.

Verdict per arm:
  IDENTICAL     NEW and OLD bit-identical in every test probability
  WITHIN_FLOOR  not identical, but no further apart than NEW and REP
  DIFFERENT     floor is zero but NEW differs from OLD: the code change moved training
  REVIEW        both differ and NEW-OLD exceeds the floor by more than the tolerance
  PARTITION_MISMATCH  train/val/test participants differ: hard failure
Overall status: PASS (all IDENTICAL or WITHIN_FLOOR), REVIEW (some arm REVIEW:
reported, does not block P2/P3), FAIL (PARTITION_MISMATCH or DIFFERENT: blocks),
INCOMPLETE (runs missing: blocks). Exit 0 for PASS or REVIEW, 1 INCOMPLETE, 2 FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlib as R  # noqa: E402

ARMS = ["WCE", "FA_FL"]


def _pick(df, source, arm):
    sub = df[(df.source == source) & (df.arm == arm) & (df.partition == "P0") & (df.fold == 0)
             & (df.init_seed == 42) & (df.arch == "efficientnet_b0")]
    return None if sub.empty else sub.iloc[0]


def _roles(run_dir):
    fp = pd.read_csv(Path(run_dir) / "fold_participants.csv", dtype={"participant_id": str})
    return fp.drop_duplicates("participant_id").set_index("participant_id")["split"].sort_index()


def compare(a, b) -> dict:
    ra, rb = _roles(a.run_dir), _roles(b.run_dir)
    same_partition = ra.index.equals(rb.index) and bool((ra == rb).all())
    pa, pb = R.predictions(a.run_dir), R.predictions(b.run_dir)
    same_rows = np.array_equal(pa["participant_id"], pb["participant_id"]) and \
        np.array_equal(pa["labels"], pb["labels"])
    out = {"run_a": a.run_id, "run_b": b.run_id, "same_partition": bool(same_partition),
           "same_test_rows": bool(same_rows)}
    if not same_rows:
        return out
    dp = np.abs(pa["probabilities"] - pb["probabilities"])
    ia, ib = pa["probabilities"].argmax(1), pb["probabilities"].argmax(1)
    fa, fb = R.participant_frame(pa), R.participant_frame(pb)
    ma, mb = R.run_metrics(a.run_dir), R.run_metrics(b.run_dir)
    out.update({
        "max_abs_prob_diff": float(dp.max()), "mean_abs_prob_diff": float(dp.mean()),
        "image_argmax_disagreement": float((ia != ib).mean()),
        "participant_argmax_disagreements": int((fa["pred"].to_numpy() != fb["pred"].to_numpy()).sum()),
        "n_participants": int(len(fa)),
        "delta_img_accuracy_pp": float(mb["img_accuracy"] - ma["img_accuracy"]),
        "delta_pt_accuracy_pp": float(mb["pt_accuracy"] - ma["pt_accuracy"]),
        "delta_pt_macro_f1": float(mb["pt_macro_f1"] - ma["pt_macro_f1"]),
        "delta_pt_balanced_accuracy_pp": float(mb["pt_balanced_accuracy"] - ma["pt_balanced_accuracy"]),
    })
    return out


def verdict(gate: dict, floor: dict) -> str:
    if not gate.get("same_partition", False) or not gate.get("same_test_rows", False):
        return "PARTITION_MISMATCH"
    if gate["max_abs_prob_diff"] == 0.0:
        return "IDENTICAL"
    if floor.get("max_abs_prob_diff", None) == 0.0:
        return "DIFFERENT"
    # Both distances are single draws from the same run-to-run noise (CUDA's
    # adaptive-average-pool backward is nondeterministic), so the tolerance is loose.
    if gate["image_argmax_disagreement"] <= 3 * floor["image_argmax_disagreement"] + 5e-3:
        return "WITHIN_FLOOR"
    return "REVIEW"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["age60_cdr", "full"], default="age60_cdr")
    args = ap.parse_args()
    df = R.all_runs(args.cohort)
    rows, missing = [], []
    for arm in ARMS:
        new, rep, old = (_pick(df, "P3", arm), _pick(df, "REPLICATE", arm), _pick(df, "published", arm))
        if new is None or rep is None or old is None:
            missing.append({"arm": arm, "new": new is not None, "replicate": rep is not None,
                            "published": old is not None})
            continue
        floor = compare(new, rep)
        gate = compare(old, new)
        rows.append({"arm": arm, "verdict": verdict(gate, floor), "noise_floor": floor, "gate": gate,
                     "code_new": new.code_fingerprint, "code_old": old.code_fingerprint})

    verdicts = [r["verdict"] for r in rows]
    if missing:
        status = "INCOMPLETE"
    elif any(v in ("PARTITION_MISMATCH", "DIFFERENT") for v in verdicts):
        status = "FAIL"            # wrong folds, or deterministic training that the code change moved
    elif any(v == "REVIEW" for v in verdicts):
        status = "REVIEW"          # larger than the floor, but both are noisy single draws: warn, do not block
    else:
        status = "PASS"
    R.OUT.mkdir(parents=True, exist_ok=True)
    payload = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "cohort": args.cohort, "status": status, "arms": rows, "missing": missing}
    (R.OUT / f"p1_gate_{args.cohort}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [f"# P1 gate and noise floor, {args.cohort}", "", f"Status: **{status}**", ""]
    for r in rows:
        f, g = r["noise_floor"], r["gate"]
        lines += [f"## {r['arm']}: {r['verdict']}", "",
                  "| quantity | noise floor (same seed, rerun) | gate (published vs this tree) |",
                  "|---|---|---|"]
        for k in ("max_abs_prob_diff", "image_argmax_disagreement", "participant_argmax_disagreements",
                  "delta_img_accuracy_pp", "delta_pt_accuracy_pp", "delta_pt_macro_f1",
                  "delta_pt_balanced_accuracy_pp", "same_partition"):
            lines.append(f"| {k} | {f.get(k)} | {g.get(k)} |")
        lines.append("")
    for m in missing:
        lines.append(f"- MISSING for {m['arm']}: new={m['new']} replicate={m['replicate']} "
                     f"published={m['published']}")
    lines += ["", "Reading: the noise floor is the smallest difference two runs with the same seed can "
              "show on this machine. Initialisation standard deviations below it are not interpretable."]
    (R.OUT / f"p1_gate_{args.cohort}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return {"PASS": 0, "REVIEW": 0, "INCOMPLETE": 1}.get(status, 2)


if __name__ == "__main__":
    raise SystemExit(main())

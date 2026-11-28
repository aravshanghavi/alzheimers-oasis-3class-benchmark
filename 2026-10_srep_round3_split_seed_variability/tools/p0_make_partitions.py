#!/usr/bin/env python3
"""P0 STAGE. Freeze every partition the round-3 runs will use, and audit them.

CPU only. No GPU, no training. A few minutes, most of it the dataset scan.

    python tools/p0_make_partitions.py                    # both cohorts
    python tools/p0_make_partitions.py --cohort age60_cdr # primary cohort only

WHAT IT DOES
------------
For each cohort (age60_cdr = 166 CDR-assessed participants aged 60+, full = 347):

1. Exports the partition every earlier run used, through the ORIGINAL code path
   (data.make_splits, StratifiedGroupKFold, shuffle=False), as label "P0".
2. Generates the new seeded partitions (labels read from the round-3 configs,
   seed1001..seed1005) with src/partitions.py, twice, and refuses to continue
   unless both passes give byte-identical files.
3. Validates every partition (hard checks, any failure stops the stage):
     - each participant in exactly one test fold; train/val/test disjoint
     - per class, test-fold counts differ by at most one
     - every training and validation set contains all three classes
     - the participant set equals the cohort exactly
4. Checks the partitions really differ: adjusted Rand index and co-test rate
   between every pair. Two partitions with ARI above 0.95 is a hard failure.
5. Compares P0 with the fold_participants.csv of every COMPLETE run already on
   disk in the 2026-08 and 2026-09 trees. This is the direct check of the
   manuscript's statement that "the partition ... was reused across all
   training objectives": every run must match P0 for its fold exactly.
6. Writes descriptive covariate balance per test fold (age, sex, MMSE, eTIV,
   nWBV). These are flags for the reader, not pass/fail.

Outputs: partitions/<cohort>/{P0,seed1001..}.csv, MANIFEST.json, and
partitions/P0_AUDIT.md plus CSVs. Exit 0 only if every hard check passed.

Partitions are frozen: if a file already exists with different content the
stage stops rather than overwrite it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import partitions as P  # noqa: E402
from src.cohort import apply_cohort_filter, find_metadata  # noqa: E402
from src.config import load_experiment_config  # noqa: E402
from src.data import scan_dataset  # noqa: E402


def md(df: pd.DataFrame, decimals: int = 4) -> str:
    if df is None or len(df) == 0:
        return "(no rows)"
    return "```\n" + df.round(decimals).to_string(index=False) + "\n```"

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "partitions"

COHORT_CONFIG = {"age60_cdr": "exp20_age60_repeated_partitions.yaml",
                 "full": "exp21_full_repeated_partitions.yaml"}

# Earlier trees whose runs must all have used P0. Paths are siblings of this tree.
OLD_TREES = ["2026-08_srep_revision_participant_level", "2026-09_instrumented_arms",
             "2026-09_permutation_null"]


def _meta_table() -> pd.DataFrame:
    path = find_metadata()
    raw = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    cols = {c.strip().upper(): c for c in raw.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)  # noqa: E731
    out = pd.DataFrame({"participant_id": raw[pick("ID", "SUBJECT ID", "SUBJECT_ID")]
                        .astype(str).str.replace(r"_MR\d+$", "", regex=True)})
    for key, names in {"age": ("AGE",), "sex": ("M/F", "SEX", "GENDER"), "mmse": ("MMSE",),
                       "etiv": ("ETIV",), "nwbv": ("NWBV",)}.items():
        c = pick(*names)
        out[key] = raw[c] if c is not None else np.nan
    out["female"] = (out["sex"].astype(str).str.upper().str[0] == "F").astype(float)
    out.loc[out["sex"].isna(), "female"] = np.nan
    for k in ("age", "mmse", "etiv", "nwbv"):
        out[k] = pd.to_numeric(out[k], errors="coerce")
    return out.drop_duplicates("participant_id")


def fold_composition(df: pd.DataFrame, part: pd.DataFrame, label: str, meta: pd.DataFrame) -> pd.DataFrame:
    per_p = df.groupby("participant_id").agg(images=("path", "size"),
                                             sessions=("session_id", "nunique")).reset_index()
    t = part.merge(per_p, on="participant_id").merge(meta, on="participant_id", how="left")
    rows = []
    n_splits = sum(c.startswith("role_fold") for c in part.columns)
    for k in range(n_splits):
        for role in ("train", "val", "test"):
            sub = t[t[f"role_fold{k}"] == role]
            rest = t[t[f"role_fold{k}"] != role]
            r = {"partition": label, "fold": k, "role": role, "participants": len(sub),
                 "cdr0": int((sub.class_3 == 0).sum()), "cdr05": int((sub.class_3 == 1).sum()),
                 "cdr_ge1": int((sub.class_3 == 2).sum()), "sessions": int(sub.sessions.sum()),
                 "images": int(sub.images.sum())}
            for cov in ("age", "female", "mmse", "etiv", "nwbv"):
                r[f"{cov}_mean"] = float(sub[cov].mean())
                sd = t[cov].std()
                r[f"{cov}_smd_vs_rest"] = float((sub[cov].mean() - rest[cov].mean()) / sd) \
                    if sd and np.isfinite(sd) and sd > 0 else float("nan")
            rows.append(r)
    return pd.DataFrame(rows)


def compare_old_runs(cohort: str, p0: pd.DataFrame) -> pd.DataFrame:
    want_filter = "cdr_age" if cohort != "full" else "none"
    roles = p0.set_index("participant_id")
    rows = []
    for tree in OLD_TREES:
        root = REPO_ROOT.parent / tree / "experiments"
        if not root.is_dir():
            continue
        for mf in sorted(root.glob("*/outputs/*/manifest.json")):
            run = mf.parent
            if not (run / "_COMPLETE").exists() or not (run / "fold_participants.csv").exists():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if ((m.get("cohort") or {}).get("filter", "none") or "none") != want_filter:
                continue
            sp = m.get("split", {}) or {}
            if sp.get("group_by") != "participant" or sp.get("allow_participant_leakage"):
                continue                                   # the leakage ablation is excluded by design
            if os.environ.get("ROUND3_ALLOW_SMOKE") != "1" and (
                    m.get("resolved_config", {}).get("train", {}).get("total_epochs", 20) < 20
                    or m.get("resolved_config", {}).get("data", {}).get("image_size", [224])[0] != 224):
                continue                                   # smoke runs
            k = int(sp.get("fold", -1))
            fp = pd.read_csv(run / "fold_participants.csv", dtype={"participant_id": str})
            got = fp.drop_duplicates("participant_id").set_index("participant_id")["split"]
            col = f"role_fold{k}"
            mism = []
            if set(got.index) != set(roles.index):
                mism.append(f"participant set differs ({len(set(got.index) ^ set(roles.index))})")
            else:
                diff = (got.reindex(roles.index) != roles[col])
                if diff.any():
                    mism.append(f"{int(diff.sum())} participant role(s) differ")
            rows.append({"tree": tree, "experiment": m.get("experiment"),
                         "loss": (m.get("loss") or {}).get("type"),
                         "params": json.dumps((m.get("loss") or {}).get("params")),
                         "fold": k, "init_seed": m.get("init_seed"), "run_id": run.name,
                         "matches_P0": not mism, "detail": "; ".join(mism)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["age60_cdr", "full", "both"], default="both")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--skip-old-runs", action="store_true",
                    help="skip step 5 (for synthetic-data tests where no earlier runs exist)")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    cohorts = ["age60_cdr", "full"] if args.cohort == "both" else [args.cohort]
    hard_fail: List[str] = []
    report: List[str] = [f"# P0 audit, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]

    cfg0 = load_experiment_config(COHORT_CONFIG[cohorts[0]])
    root = args.data_root or cfg0["data"]["root"]
    print(f"scanning {root} ...", flush=True)
    scan = scan_dataset(root, cfg0["data"]["original_classes"], cfg0["data"]["class_map"])
    print(f"  {len(scan):,} images, {scan.participant_id.nunique()} participants", flush=True)
    try:
        meta = _meta_table()
    except Exception as exc:                                   # noqa: BLE001
        print(f"  metadata workbook not readable ({exc}); covariate balance skipped")
        meta = pd.DataFrame({"participant_id": scan.participant_id.unique()})
        for k in ("age", "female", "mmse", "etiv", "nwbv"):
            meta[k] = np.nan

    import sklearn
    versions = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}

    for cohort in cohorts:
        cfg = load_experiment_config(COHORT_CONFIG[cohort])
        cfg["data"]["root"] = root
        assert P.cohort_tag(cfg) == cohort, (P.cohort_tag(cfg), cohort)
        df, info = apply_cohort_filter(scan, cfg)
        pt = P.participant_table(df)
        pdir = P.partition_dir(cfg)
        labels = [str(x) for x in cfg["sweep"]["splits"]]
        n_splits = int(cfg["split"]["n_splits"])
        print(f"\n== {cohort}: {len(pt)} participants, class counts "
              f"{pt.class_3.value_counts().sort_index().tolist()} -> {pdir}", flush=True)
        report += [f"## Cohort {cohort}", "",
                   f"{len(pt)} participants; per class {pt.class_3.value_counts().sort_index().tolist()}; "
                   f"{len(df):,} images.", ""]

        built: Dict[str, pd.DataFrame] = {}
        # 1. P0 through the legacy path
        p0 = P.export_legacy(df, cfg)
        built[P.P0_LABEL] = p0
        e = P.write_partition(p0, pdir, P.P0_LABEL, {
            "generator": "legacy StratifiedGroupKFold(shuffle=False) via data.make_splits",
            "seed": None, **versions})
        print(f"  P0        sha256 {e['sha256'][:12]}")
        # 2. seeded partitions, built twice
        for label in labels:
            if not label.startswith("seed"):
                raise SystemExit(f"unexpected partition label {label!r} in {COHORT_CONFIG[cohort]}")
            seed = int(label[4:])
            a = P.generate(pt, seed, n_splits, int(cfg["split"]["val_n_splits"]))
            b = P.generate(pt, seed, n_splits, int(cfg["split"]["val_n_splits"]))
            if P.to_csv_bytes(a) != P.to_csv_bytes(b):
                hard_fail.append(f"{cohort}/{label}: generation is not deterministic")
                continue
            built[label] = a
            e = P.write_partition(a, pdir, label, {"generator": P.GENERATOR_NAME, "seed": seed,
                                                   **versions})
            print(f"  {label:<9} sha256 {e['sha256'][:12]}")
        # 3. validation, re-reading from disk so the checked bytes are the frozen bytes
        for label in built:
            part, _ = P.load_partition(pdir, label)
            fails = P.validate(part, pt, n_splits)
            for f in fails:
                hard_fail.append(f"{cohort}/{label}: {f}")
        # 4. distinctness
        names = list(built)
        sim = []
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                fa = built[x].set_index("participant_id")["test_fold"]
                fb = built[y].set_index("participant_id")["test_fold"].reindex(fa.index)
                ari = P.adjusted_rand(fa.to_numpy(), fb.to_numpy())
                ct = P.co_test_rate(fa.to_numpy(), fb.to_numpy())
                sim.append({"a": x, "b": y, "adjusted_rand": round(ari, 4), "co_test_rate": round(ct, 4)})
                if ari > 0.95:
                    hard_fail.append(f"{cohort}: partitions {x} and {y} are near-identical (ARI {ari:.3f})")
        sim = pd.DataFrame(sim)
        sim.to_csv(OUT / f"P0_AUDIT_similarity_{cohort}.csv", index=False)
        # 5. P0 against every earlier run
        if not args.skip_old_runs:
            old = compare_old_runs(cohort, p0)
            old.to_csv(OUT / f"P0_AUDIT_old_runs_{cohort}.csv", index=False)
            n_bad = int((~old["matches_P0"]).sum()) if len(old) else 0
            if len(old) == 0:
                hard_fail.append(f"{cohort}: no earlier COMPLETE runs found to compare with P0 "
                                 f"(expected sibling trees {OLD_TREES})")
            if n_bad:
                hard_fail.append(f"{cohort}: {n_bad} of {len(old)} earlier runs do NOT match P0")
            by = (old.groupby(["tree", "experiment", "loss", "params"])
                  .agg(runs=("run_id", "size"), folds=("fold", lambda s: ",".join(map(str, sorted(set(s))))),
                       seeds=("init_seed", lambda s: ",".join(map(str, sorted(set(s))))),
                       all_match=("matches_P0", "all")).reset_index()) if len(old) else pd.DataFrame()
            report += ["### Earlier runs against P0", "",
                       f"{len(old)} COMPLETE runs compared, {n_bad} mismatches.", "",
                       md(by) if len(by) else "(none)", ""]
        # 6. composition and covariate balance
        comp = pd.concat([fold_composition(df, built[l], l, meta) for l in built], ignore_index=True)
        comp.to_csv(OUT / f"P0_AUDIT_composition_{cohort}.csv", index=False)
        test = comp[comp.role == "test"]
        flags = test[(test["age_smd_vs_rest"].abs() > 0.5) | (test["mmse_smd_vs_rest"].abs() > 0.5)]
        report += ["### Test-fold composition", "",
                   md(test[["partition", "fold", "participants", "cdr0", "cdr05", "cdr_ge1",
                            "sessions", "images", "age_mean", "female_mean", "mmse_mean"]], 2), "",
                   "### Similarity between partitions", "",
                   "Co-test rate is about 0.2 for independent five-fold partitions and 1.0 for "
                   "identical ones.", "", md(sim), "",
                   f"Covariate flags (|standardised mean difference| > 0.5 for age or MMSE, test fold "
                   f"against the rest; descriptive only): {len(flags)}", ""]
        if len(flags):
            report += [md(flags[["partition", "fold", "age_smd_vs_rest", "mmse_smd_vs_rest"]], 3), ""]

    report += ["## Verdict", ""]
    report += ([f"- FAIL: {f}" for f in hard_fail] if hard_fail else
               ["- PASS: every hard check passed. Partitions are frozen and may be used."])
    OUT.mkdir(exist_ok=True)
    (OUT / "P0_AUDIT.md").write_text("\n".join(report), encoding="utf-8")
    print("\n" + ("\n".join(f"FAIL: {f}" for f in hard_fail) if hard_fail else "P0 PASS"))
    print(f"report: {OUT / 'P0_AUDIT.md'}")
    return 2 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

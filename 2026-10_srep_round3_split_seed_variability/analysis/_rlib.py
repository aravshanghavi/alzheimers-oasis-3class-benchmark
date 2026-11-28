"""Shared helpers for the round-3 analyses (r01, r10, r20, r30).

Unit of analysis follows the manuscript: a participant's prediction is the mean
of the predicted distributions over that participant's images, then argmax.
Image-level numbers are computed alongside and always labelled as such.

Runs are read from THIS tree and, for the published reference ("P0"), from the
sibling 2026-08 and 2026-09 trees. Every run is identified by
(source, experiment, arm, partition, fold, init_seed). Two COMPLETE runs with
the same identity are an error, not something to average.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.arms import arm_from_manifest  # noqa: E402

OUT = ROOT / "analysis" / "outputs"
SIBLING = ROOT.parent

CLASS_NAMES = ["CDR 0", "CDR 0.5", "CDR >= 1"]

# Where each cohort's published (P0, seed 42) runs live. These are the runs
# behind the 30 Sep 2026 manuscript's Tables 5-7.
PUBLISHED = {
    "age60_cdr": [("2026-09_instrumented_arms",
                   ["exp10_age60_main", "exp11_age60_gamma137", "exp12_age60_gamma200",
                    "exp13_age60_gamma269", "exp15_age60_unweighted"])],
    "full": [("2026-08_srep_revision_participant_level",
              ["exp01_main_sweep", "exp02_class_balanced", "exp07_focal_gamma137",
               "exp08_focal_gamma200"])],
}
# Published fold-0 initialisation ablation (full cohort only).
PUBLISHED_INIT = {"full": [("2026-08_srep_revision_participant_level", ["exp03_init_variance"])]}

NEW = {
    "age60_cdr": {"P2": "exp20_age60_repeated_partitions", "P3": "exp22_age60_init_seeds",
                  "REPLICATE": "exp30_age60_gate_replicate", "ARCH": "exp24_age60_arch_resnet50"},
    "full": {"P2": "exp21_full_repeated_partitions", "P3": "exp23_full_init_seeds",
             "REPLICATE": "exp31_full_gate_replicate"},
}
EXPECTED_N = {"age60_cdr": 166, "full": 347}


# ---------------------------------------------------------------------------
# Run discovery
# ---------------------------------------------------------------------------

def _cohort_of(m: Dict) -> str:
    c = (m.get("cohort") or {})
    f = (c.get("filter") or "none").lower()
    if f in ("none", "full", ""):
        return "full"
    age = c.get("min_age", 60)
    try:
        age = int(float(age))
    except Exception:
        pass
    return f"age{age}_cdr"


def _production(m: Dict) -> Tuple[bool, str]:
    rc = m.get("resolved_config") or {}
    tr, dt, md = rc.get("train", {}), rc.get("data", {}), rc.get("model", {})
    if os.environ.get("ROUND3_ALLOW_SMOKE") == "1":      # sandbox tests only
        tr, dt, md = {}, {}, {}
    if tr.get("total_epochs", 20) != 20 or tr.get("warmup_epochs", 5) != 5:
        return False, "epochs differ from protocol (smoke run)"
    if (dt.get("image_size") or [224])[0] != 224:
        return False, "image size differs from protocol (smoke run)"
    if md.get("pretrained", True) is False:
        return False, "no pretrained weights (smoke run)"
    if (m.get("split") or {}).get("allow_participant_leakage"):
        return False, "leakage ablation"
    if (m.get("split") or {}).get("group_by", "participant") != "participant":
        return False, "session-level grouping"
    if m.get("context_slices", 1) != 1:
        return False, "2.5D input"
    if m.get("permutation"):
        return False, "permuted labels"
    return True, ""


def load_runs(tree: str, experiments: Iterable[str], source: str) -> pd.DataFrame:
    base = ROOT if tree == "." else SIBLING / tree
    rows = []
    for exp in experiments:
        outdir = base / "experiments" / exp / "outputs"
        if not outdir.is_dir():
            continue
        for mf in sorted(outdir.glob("*/manifest.json")):
            run = mf.parent
            if not (run / "_COMPLETE").exists():
                continue
            m = json.loads(mf.read_text(encoding="utf-8"))
            ok, why = _production(m)
            sp = m.get("split") or {}
            part = sp.get("partition")
            if part in (None, "fixed") and not sp.get("shuffle", False):
                part = "P0"                     # the legacy deterministic splitter IS P0
            rows.append({
                "source": source, "tree": tree, "experiment": m.get("experiment"),
                "run_dir": str(run), "run_id": run.name, "arm": arm_from_manifest(m),
                "loss": (m.get("loss") or {}).get("type"), "cohort": _cohort_of(m),
                "partition": part, "fold": int(sp.get("fold", -1)),
                "init_seed": int(m.get("init_seed", -1)),
                "arch": ((m.get("resolved_config") or {}).get("model") or {}).get("arch", "efficientnet_b0"),
                "code_fingerprint": (m.get("code_fingerprint") or "")[:8],
                "duration_s": m.get("duration_seconds"),
                "effective_gamma": ((m.get("criterion") or {}).get("effective_gamma")),
                "head_sha256": ((m.get("init_fingerprint") or {}).get("head_sha256")),
                "backbone_sha256": ((m.get("init_fingerprint") or {}).get("backbone_sha256")),
                "n_train_participants": ((m.get("data") or {}).get("participants") or {}).get("train"),
                "n_test_participants": ((m.get("data") or {}).get("participants") or {}).get("test"),
                "production": ok, "excluded_because": why,
            })
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df["production"]].copy()
        key = ["source", "experiment", "arm", "partition", "fold", "init_seed", "arch"]
        dup = df[df.duplicated(key, keep=False)]
        if len(dup):
            raise RuntimeError("duplicate COMPLETE runs for one identity; resolve before analysis:\n"
                               + dup[key + ["run_id"]].to_string())
    return df


def all_runs(cohort: str) -> pd.DataFrame:
    frames = []
    for tree, exps in PUBLISHED.get(cohort, []):
        frames.append(load_runs(tree, exps, "published"))
    for tree, exps in PUBLISHED_INIT.get(cohort, []):
        frames.append(load_runs(tree, exps, "published_init"))
    for role, exp in NEW.get(cohort, {}).items():
        frames.append(load_runs(".", [exp], role))
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df[df["cohort"] == cohort].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Predictions and metrics
# ---------------------------------------------------------------------------

_PRED_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def predictions(run_dir: str) -> Dict[str, np.ndarray]:
    if run_dir not in _PRED_CACHE:
        z = np.load(Path(run_dir) / "predictions_test.npz", allow_pickle=False)
        _PRED_CACHE[run_dir] = {"probabilities": z["probabilities"].astype(np.float64),
                                "labels": z["labels"].astype(int),
                                "participant_id": z["participant_id"].astype(str)}
    return _PRED_CACHE[run_dir]


def participant_frame(pred: Dict[str, np.ndarray]) -> pd.DataFrame:
    p = pred["probabilities"]
    df = pd.DataFrame({"participant_id": pred["participant_id"], "label": pred["labels"],
                       "p0": p[:, 0], "p1": p[:, 1], "p2": p[:, 2]})
    g = df.groupby("participant_id")
    if (g["label"].nunique() > 1).any():
        raise RuntimeError("a participant has images with different labels")
    out = g.agg(label=("label", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"),
                n_images=("label", "size")).reset_index()
    out["pred"] = out[["p0", "p1", "p2"]].to_numpy().argmax(1)
    return out


def metrics(y: np.ndarray, yhat: np.ndarray, k: int = 3) -> Dict[str, float]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, recall_score)
    y = np.asarray(y, int); yhat = np.asarray(yhat, int)
    labels = list(range(k))
    rec = recall_score(y, yhat, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y, yhat, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y, yhat, labels=labels)
    out = {"accuracy": 100.0 * accuracy_score(y, yhat),
           "macro_f1": float(f1_score(y, yhat, labels=labels, average="macro", zero_division=0)),
           "balanced_accuracy": 100.0 * balanced_accuracy_score(y, yhat)}
    for c in labels:
        out[f"recall_c{c}"] = float(rec[c])
        out[f"f1_c{c}"] = float(f1[c])
        out[f"tp_c{c}"] = int(cm[c, c])
        out[f"n_c{c}"] = int(cm[c].sum())
    return out


def run_metrics(run_dir: str, verify: bool = True) -> Dict[str, float]:
    pr = predictions(run_dir)
    img = metrics(pr["labels"], pr["probabilities"].argmax(1))
    if verify:
        mj = json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8")).get("test", {})
        if "accuracy" in mj and (abs(mj["accuracy"] - img["accuracy"]) > 1e-6
                                 or abs(mj.get("macro_f1", img["macro_f1"]) - img["macro_f1"]) > 1e-6):
            raise RuntimeError(f"{run_dir}: recomputed image-level metrics do not match metrics.json "
                               f"({img['accuracy']:.6f} vs {mj['accuracy']:.6f})")
    pf = participant_frame(pr)
    part = metrics(pf["label"], pf["pred"])
    out = {f"img_{k}": v for k, v in img.items()}
    out.update({f"pt_{k}": v for k, v in part.items()})
    out["n_participants"] = int(len(pf))
    return out


def pooled(run_dirs: List[str], expected_n: Optional[int]) -> pd.DataFrame:
    """Concatenate the participant predictions of the five test folds of one
    repetition. Refuses unless every participant appears exactly once."""
    frames = [participant_frame(predictions(d)) for d in run_dirs]
    pf = pd.concat(frames, ignore_index=True)
    if pf["participant_id"].duplicated().any():
        raise RuntimeError("a participant appears in more than one test fold of one repetition")
    if expected_n is not None and len(pf) != expected_n:
        raise RuntimeError(f"pooled repetition has {len(pf)} participants, expected {expected_n}")
    return pf


def pooled_image_metrics(run_dirs: List[str]) -> Dict[str, float]:
    ys, ps = [], []
    for d in run_dirs:
        pr = predictions(d)
        ys.append(pr["labels"]); ps.append(pr["probabilities"].argmax(1))
    return metrics(np.concatenate(ys), np.concatenate(ps))


# ---------------------------------------------------------------------------
# Small statistics
# ---------------------------------------------------------------------------

def sd_ci(sd: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Chi-square interval for a standard deviation from n values (normal theory)."""
    from scipy.stats import chi2
    if n < 2 or not np.isfinite(sd):
        return (float("nan"), float("nan"))
    df = n - 1
    return (float(sd * math.sqrt(df / chi2.ppf(1 - alpha / 2, df))),
            float(sd * math.sqrt(df / chi2.ppf(alpha / 2, df))))


def var_ratio_ci(v1: float, n1: int, v2: float, n2: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    from scipy.stats import f
    if v2 <= 0 or n1 < 2 or n2 < 2:
        return (float("nan"),) * 3
    r = v1 / v2
    return (float(r), float(r / f.ppf(1 - alpha / 2, n1 - 1, n2 - 1)),
            float(r / f.ppf(alpha / 2, n1 - 1, n2 - 1)))


def nadeau_bengio(diffs: np.ndarray, test_train_ratio: float) -> Dict[str, float]:
    """Corrected resampled t-test (Nadeau and Bengio 2003) over J fold-level
    differences from repeated cross-validation. Reported as descriptive."""
    from scipy.stats import t as tdist
    d = np.asarray(diffs, float)
    j = len(d)
    if j < 2:
        return {"mean": float("nan"), "t": float("nan"), "p": float("nan"), "J": j}
    var = d.var(ddof=1)
    se = math.sqrt((1.0 / j + test_train_ratio) * var) if var > 0 else float("nan")
    t = float(d.mean() / se) if se and se > 0 else float("nan")
    p = float(2 * tdist.sf(abs(t), j - 1)) if np.isfinite(t) else float("nan")
    return {"mean": float(d.mean()), "t": t, "p": p, "J": j, "test_train_ratio": test_train_ratio}


def kendall_w(rank_matrix: np.ndarray) -> float:
    """rank_matrix: m raters (repetitions) x n items (arms), average ranks.
    Kendall's W without tie correction."""
    r = np.asarray(rank_matrix, float)
    m, n = r.shape
    if m < 2 or n < 2:
        return float("nan")
    s = ((r.sum(0) - r.sum(0).mean()) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def bootstrap_diff_vs_constant(pf: pd.DataFrame, n_boot: int = 2000, seed: int = 20261013
                               ) -> Tuple[float, float, float]:
    """Participant bootstrap of (accuracy - accuracy of always predicting the
    majority class of this cohort), in percentage points."""
    y = pf["label"].to_numpy(); yh = pf["pred"].to_numpy()
    maj = np.bincount(y, minlength=3).argmax()
    rng = np.random.default_rng(seed)
    n = len(y)
    obs = 100.0 * ((yh == y).mean() - (y == maj).mean())
    draws = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        draws[b] = 100.0 * ((yh[i] == y[i]).mean() - (y[i] == maj).mean())
    return obs, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def md(df: pd.DataFrame, decimals: int = 4) -> str:
    """Plain-text table for the .md summaries (pandas only; the env has no tabulate)."""
    if df is None or len(df) == 0:
        return "(no rows)"
    return "```\n" + df.round(decimals).to_string(index=False) + "\n```"

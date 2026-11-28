"""Training objectives ("arms"), defined once.

WHY THIS FILE EXISTS
--------------------
In the 2026-08 and 2026-09 trees an objective was identified by its loss TYPE,
and the focal-loss controls (gamma 1.37, 2.0, 2.69) had to live in separate
experiment folders because three of them share the type "FocalLoss". The
round-3 experiments run every objective inside ONE experiment over several
partitions, so an objective needs a name that is unique on its own.

Every arm here carries its full loss parameters. A config lists arm NAMES only
and the parameters come from this table, so there is exactly one place where
"FL_g2.69" is defined and the analysis can map any old manifest back to the
same name (see ``arm_from_manifest``).

The parameters are copied from the configs that produced the submitted 30 Sep
2026 manuscript (Table 3):
  config/base.yaml                 FA_FL, FocalLoss 3.0, LDAM, WCE
  exp02/exp10 ClassBalanced        beta 0.9999
  exp07/exp11, exp08/exp12, exp13  FocalLoss 1.37, 2.0, 2.69
  exp15                            ClassBalanced beta 0.999 (weights numerically uniform)
"""
from __future__ import annotations

from typing import Dict, List, Optional

# name -> (loss type, params). Order is the PRIORITY order used by the round-3
# queues: the two arms the reviewer names first, then the remaining objectives,
# then the reference arm.
ARMS: Dict[str, Dict] = {
    "WCE":         {"loss": "WCE",           "params": {}},
    "FA_FL":       {"loss": "FA_FL",         "params": {"gamma_base": 1.0, "lambda_val": 7.0}},
    "FL_g3.0":     {"loss": "FocalLoss",     "params": {"gamma": 3.0}},
    "LDAM":        {"loss": "LDAM",          "params": {"s": 30.0, "max_m": 0.5}},
    "CB_b0.9999":  {"loss": "ClassBalanced", "params": {"beta": 0.9999, "gamma": 0.0}},
    "FL_g1.37":    {"loss": "FocalLoss",     "params": {"gamma": 1.37}},
    "FL_g2.0":     {"loss": "FocalLoss",     "params": {"gamma": 2.0}},
    "FL_g2.69":    {"loss": "FocalLoss",     "params": {"gamma": 2.69}},
    "CB_b0.999_ref": {"loss": "ClassBalanced", "params": {"beta": 0.999, "gamma": 0.0}},
}

# The seven objectives of the full-cohort comparison (manuscript Tables 3, 5, 6).
FULL_COHORT_ARMS: List[str] = ["WCE", "FA_FL", "FL_g3.0", "LDAM", "CB_b0.9999",
                               "FL_g1.37", "FL_g2.0"]
# The nine restricted-cohort arms: the seven plus FL at FA-FL's effective
# exponent and the no-correction reference (manuscript Table 3, rows marked r).
RESTRICTED_COHORT_ARMS: List[str] = FULL_COHORT_ARMS + ["FL_g2.69", "CB_b0.999_ref"]
# The pair the reviewer names as the minimum ("targeted robustness analysis").
PRIMARY_PAIR: List[str] = ["WCE", "FA_FL"]


class ArmError(ValueError):
    pass


def resolve(name: str) -> Dict:
    if name not in ARMS:
        raise ArmError(f"unknown arm {name!r}; known arms: {list(ARMS)}")
    a = ARMS[name]
    return {"name": name, "loss": a["loss"], "params": dict(a["params"])}


def _close(a: Dict, b: Dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        try:
            if abs(float(a[k]) - float(b[k])) > 1e-12:
                return False
        except (TypeError, ValueError):
            if a[k] != b[k]:
                return False
    return True


def arm_from_loss(loss_type: str, params: Optional[Dict]) -> Optional[str]:
    """Map a (loss type, params) pair back to an arm name, or None if it matches
    no registered arm. Used to read manifests written by the older trees."""
    params = params or {}
    for name, a in ARMS.items():
        if a["loss"] == loss_type and _close(a["params"], params):
            return name
    return None


def arm_from_manifest(manifest: Dict) -> Optional[str]:
    if manifest.get("arm"):
        return manifest["arm"]
    loss = manifest.get("loss") or {}
    return arm_from_loss(loss.get("type"), loss.get("params"))

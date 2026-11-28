"""Small synthetic frames with the real cohorts' participant structure."""
from __future__ import annotations

import numpy as np
import pandas as pd


def frame(counts=(85, 58, 23), multi_session=0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, pid = [], 1
    for cls, n in enumerate(counts):
        for _ in range(n):
            p = f"OAS1_{pid:04d}"
            n_sess = 2 if (cls == 0 and multi_session > 0) else 1
            if n_sess == 2:
                multi_session -= 1
            for s in range(1, n_sess + 1):
                for acq in range(1, int(rng.integers(2, 5)) + 1):
                    for sl in (100, 101):
                        rows.append({"participant_id": p, "session_id": f"{p}_MR{s}",
                                     "acquisition": acq, "slice_idx": sl,
                                     "path": f"/x/{p}_MR{s}_mpr-{acq}_{sl}.jpg", "class_3": cls})
            pid += 1
    return pd.DataFrame(rows)


def cfg(n_splits=5) -> dict:
    return {"split": {"strategy": "grouped_kfold", "group_by": "participant", "n_splits": n_splits,
                      "fold": 0, "val_n_splits": 5, "shuffle": False, "split_seed": None,
                      "partition_dir": "partitions"},
            "data": {"cohort": {"filter": "cdr_age", "min_age": 60, "require_cdr": True}}}

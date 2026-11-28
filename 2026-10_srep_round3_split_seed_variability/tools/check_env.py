#!/usr/bin/env python3
"""Environment check, run first by every stage. Seconds.

Confirms the active Python is the 'alzheimers' conda environment the earlier
runs used (versions recorded in every 2026-09 environment.txt), that the data
folder and the OASIS metadata workbook are reachable, and, for GPU stages,
that CUDA is available. Exit 0 if fine, 2 with a list of problems otherwise.
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Exact versions behind every completed run in the 2026-08 and 2026-09 trees.
EXPECTED = {"torch": "2.4.1", "torchvision": "0.19.1", "sklearn": "1.5.2"}
REQUIRED = ["numpy", "pandas", "scipy", "matplotlib", "yaml", "PIL", "openpyxl"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="also require CUDA")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="sandbox tests only: report but do not fail on version differences")
    args = ap.parse_args()
    problems, notes = [], []

    if sys.version_info[:2] != (3, 10):
        (notes if args.allow_version_mismatch else problems).append(
            f"Python {platform.python_version()} (the alzheimers env is 3.10.15)")
    for mod, want in EXPECTED.items():
        try:
            got = importlib.import_module(mod).__version__.split("+")[0]
            if got != want:
                (notes if args.allow_version_mismatch else problems).append(
                    f"{mod} {got}, expected {want}. Is the 'alzheimers' env active?")
        except Exception as exc:                               # noqa: BLE001
            problems.append(f"cannot import {mod}: {exc}")
    for mod in REQUIRED:
        try:
            importlib.import_module(mod)
        except Exception as exc:                               # noqa: BLE001
            problems.append(f"cannot import {mod}: {exc}")

    from src.config import load_experiment_config
    cfg = load_experiment_config("exp20_age60_repeated_partitions.yaml")
    root = Path(args.data_root or cfg["data"]["root"])
    if not root.is_dir():
        problems.append(f"data folder not found: {root}")
    try:
        from src.cohort import find_metadata
        notes.append(f"metadata workbook: {find_metadata()}")
    except Exception as exc:                                   # noqa: BLE001
        problems.append(f"OASIS metadata workbook not found: {exc}")
    if args.gpu:
        import torch
        if not torch.cuda.is_available():
            problems.append("CUDA is not available; GPU stages would run on CPU for days")
        else:
            notes.append(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"python {platform.python_version()} at {sys.executable}")
    for n in notes:
        print(f"  note: {n}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    print("ENV OK" if not problems else "ENV NOT READY")
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())

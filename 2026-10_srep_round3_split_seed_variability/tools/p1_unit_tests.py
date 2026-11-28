#!/usr/bin/env python3
"""P1 unit tests. CPU only, under a minute, no data and no network needed.

    python tools/p1_unit_tests.py

Runs every test_* function in tests/*.py without needing pytest. Writes
analysis/outputs/p1_unit_tests.json. Exit 0 only if all pass.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    results = []
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        mod = importlib.import_module(f.stem)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(mod, name)()
                results.append({"test": f"{f.stem}.{name}", "pass": True, "seconds": round(time.time() - t0, 2)})
                print(f"PASS  {f.stem}.{name}")
            except Exception:                                   # noqa: BLE001
                tb = traceback.format_exc()
                results.append({"test": f"{f.stem}.{name}", "pass": False, "error": tb})
                print(f"FAIL  {f.stem}.{name}\n{tb}")
    n_fail = sum(not r["pass"] for r in results)
    out = ROOT / "analysis" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "p1_unit_tests.json").write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_tests": len(results), "n_failed": n_fail, "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

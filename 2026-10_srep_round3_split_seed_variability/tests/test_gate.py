"""Gate verdict logic of analysis/r01_gate_and_noise_floor.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from r01_gate_and_noise_floor import verdict  # noqa: E402


def _g(maxdiff, dis, part=True):
    return {"same_partition": part, "same_test_rows": part, "max_abs_prob_diff": maxdiff,
            "image_argmax_disagreement": dis}


def test_verdicts():
    assert verdict(_g(0.0, 0.0), _g(0.0, 0.0)) == "IDENTICAL"
    assert verdict(_g(0.1, 0.02), _g(0.0, 0.0)) == "DIFFERENT"          # deterministic, yet moved
    assert verdict(_g(0.1, 0.02), _g(0.1, 0.015)) == "WITHIN_FLOOR"     # GPU noise both ways
    assert verdict(_g(0.3, 0.20), _g(0.1, 0.01)) == "REVIEW"
    assert verdict(_g(0.0, 0.0, part=False), _g(0.0, 0.0)) == "PARTITION_MISMATCH"

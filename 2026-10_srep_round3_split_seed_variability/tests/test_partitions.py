"""Partition generator, legacy export and file loading."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np

from _fixtures import cfg as make_cfg, frame
from src import partitions as P
from src.data import make_splits


def _check_basic(part, pt, n=5):
    fails = P.validate(part, pt, n)
    assert not fails, fails
    # every participant in exactly one test fold, roles disjoint per fold
    assert part["participant_id"].is_unique
    for k in range(n):
        r = part[f"role_fold{k}"]
        assert set(r) == {"train", "val", "test"}
        val = part[(r == "val")]
        dev = part[part.test_fold != k]
        # validation is about one fifth of the development set, per class within one
        for c in range(3):
            n_dev = int((dev.class_3 == c).sum())
            n_val = int((val.class_3 == c).sum())
            assert abs(n_val - n_dev / 5) <= 1, (k, c, n_val, n_dev)


def test_generate_restricted_and_full_shapes():
    for counts in [(85, 58, 23), (266, 58, 23)]:
        pt = P.participant_table(frame(counts))
        for seed in (1001, 1002, 1003, 1004, 1005):
            part = P.generate(pt, seed)
            _check_basic(part, pt)
            sizes = part.test_fold.value_counts()
            assert sizes.max() - sizes.min() <= 1


def test_generate_is_deterministic_and_seed_dependent():
    pt = P.participant_table(frame())
    a, b = P.generate(pt, 1001), P.generate(pt, 1001)
    assert P.to_csv_bytes(a) == P.to_csv_bytes(b)
    c = P.generate(pt, 1002)
    fa = a.set_index("participant_id").test_fold
    fc = c.set_index("participant_id").test_fold.reindex(fa.index)
    assert P.adjusted_rand(fa.to_numpy(), fc.to_numpy()) < 0.5
    rate = P.co_test_rate(fa.to_numpy(), fc.to_numpy())
    assert 0.1 < rate < 0.35, rate
    assert P.co_test_rate(fa.to_numpy(), fa.to_numpy()) == 1.0


def test_validate_catches_defects():
    pt = P.participant_table(frame())
    part = P.generate(pt, 1001)
    bad = part.copy(); bad.loc[0, "role_fold0"] = "test" if bad.loc[0, "test_fold"] != 0 else "train"
    assert P.validate(bad, pt)
    bad = part.iloc[1:].copy()
    assert P.validate(bad, pt)
    bad = part.copy(); bad.loc[bad.class_3 == 2, "test_fold"] = 0
    assert P.validate(bad, pt)


def test_legacy_export_equals_make_splits_and_loads_back_identically():
    df = frame((85, 58, 23))
    c = make_cfg()
    p0 = P.export_legacy(df, c)
    pt = P.participant_table(df)
    assert not P.validate(p0, pt), P.validate(p0, pt)
    with tempfile.TemporaryDirectory() as td:
        c2 = copy.deepcopy(c)
        c2["split"]["partition_dir"] = td
        pdir = P.partition_dir(c2)
        P.write_partition(p0, pdir, "P0", {"generator": "legacy"})
        for k in range(5):
            legacy = copy.deepcopy(c); legacy["split"]["fold"] = k
            want = make_splits(df, legacy)
            run = copy.deepcopy(c2)
            run["split"].update({"strategy": "partition_file", "partition": "P0", "fold": k})
            got, info = P.splits_for_run(df, run)
            for name in ("train", "val", "test"):
                assert np.array_equal(want[name], got[name]), (k, name)
            assert info["cohort_tag"] == "age60_cdr"


def test_frozen_file_cannot_be_changed_or_tampered():
    df = frame()
    pt = P.participant_table(df)
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td) / "age60_cdr"
        P.write_partition(P.generate(pt, 1001), pdir, "seed1001", {})
        # writing the same content again is allowed (idempotent)
        P.write_partition(P.generate(pt, 1001), pdir, "seed1001", {})
        try:
            P.write_partition(P.generate(pt, 1002), pdir, "seed1001", {})
            raise AssertionError("overwrite with different content was allowed")
        except P.PartitionError:
            pass
        f = pdir / "seed1001.csv"
        f.write_bytes(f.read_bytes().replace(b",train", b",val", 1))
        try:
            P.load_partition(pdir, "seed1001")
            raise AssertionError("tampered file was accepted")
        except P.PartitionError:
            pass


def test_partition_rejects_other_cohort():
    df = frame((85, 58, 23))
    other = frame((90, 58, 23))
    c = make_cfg()
    with tempfile.TemporaryDirectory() as td:
        c["split"]["partition_dir"] = td
        P.write_partition(P.generate(P.participant_table(df), 1001), P.partition_dir(c), "seed1001", {})
        c["split"].update({"strategy": "partition_file", "partition": "seed1001", "fold": 0})
        try:
            P.splits_for_run(other, c)
            raise AssertionError("partition for another cohort was accepted")
        except P.PartitionError:
            pass


def test_multi_session_participants_stay_together():
    df = frame((266, 58, 23), multi_session=19)
    pt = P.participant_table(df)
    part = P.generate(pt, 1003)
    c = make_cfg(); c["data"]["cohort"] = {"filter": "none"}
    with tempfile.TemporaryDirectory() as td:
        c["split"]["partition_dir"] = td
        P.write_partition(part, P.partition_dir(c), "seed1003", {})
        for k in range(5):
            c["split"].update({"strategy": "partition_file", "partition": "seed1003", "fold": k})
            sp, _ = P.splits_for_run(df, c)
            owner = {}
            for name, idx in sp.items():
                for s in df.iloc[idx]["session_id"]:
                    owner.setdefault(s, set()).add(name)
            assert all(len(v) == 1 for v in owner.values())
            assert sum(len(v) for v in sp.values()) == len(df)

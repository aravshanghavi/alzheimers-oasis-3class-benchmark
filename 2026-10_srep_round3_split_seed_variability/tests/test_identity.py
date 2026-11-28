"""Run identity: the partition label and the arm are part of every key."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from src import provenance as pv
from src.arms import ARMS, RESTRICTED_COHORT_ARMS, arm_from_loss, arm_from_manifest, resolve
from src.runner import (RunSpec, config_for_spec, expand_sweep, filter_specs, find_existing,
                        make_spec)


def _cfg():
    from src.config import load_experiment_config
    return load_experiment_config("exp20_age60_repeated_partitions.yaml")


def test_expand_sweep_order_and_count():
    c = _cfg()
    specs = expand_sweep(c)
    assert len(specs) == 9 * 5 * 5
    assert len(set(specs)) == len(specs)
    # partition-outer, then arm in priority order
    assert [s.split for s in specs[:45]] == ["seed1001"] * 45
    assert specs[0].arm == "WCE" and specs[5].arm == "FA_FL"


def test_config_for_spec_sets_arm_params_and_partition():
    c = _cfg()
    s = make_spec("FL_g2.69", 3, "seed1004", 42)
    rc = config_for_spec(c, s)
    assert rc["loss"]["type"] == "FocalLoss"
    assert rc["loss"]["params"]["FocalLoss"] == {"gamma": 2.69}
    assert rc["split"]["partition"] == "seed1004" and rc["split"]["fold"] == 3
    assert rc["arm"] == "FL_g2.69"
    s2 = make_spec("CB_b0.999_ref", 0, "seed1001", 42)
    assert config_for_spec(c, s2)["loss"]["params"]["ClassBalanced"]["beta"] == 0.999


def test_filters():
    c = _cfg()
    specs = expand_sweep(c)
    ns = argparse.Namespace(arms="WCE,FA_FL", splits=None, folds=None, seeds=None, only=None)
    got = filter_specs(specs, ns)
    assert len(got) == 50 and {s.arm for s in got} == {"WCE", "FA_FL"}
    ns = argparse.Namespace(arms=None, splits="seed1002", folds="0,1", seeds="42", only="LDAM")
    got = filter_specs(specs, ns)
    assert len(got) == 2 and all(s.arm == "LDAM" and s.split == "seed1002" for s in got)


def _fake_run(out: Path, spec: RunSpec, code: str, cfg_fp: str, exp="exp20_age60_repeated_partitions"):
    rid = pv.build_run_id(timestamp="20261013-000000", experiment=exp, loss=spec.arm, fold=spec.fold,
                          split_seed=spec.split, init_seed=spec.init_seed, fingerprint=code)
    d = out / rid
    d.mkdir(parents=True)
    (d / "_COMPLETE").touch()
    m = {"experiment": exp, "arm": spec.arm, "loss": {"type": spec.loss},
         "split": {"fold": spec.fold, "partition": spec.split}, "init_seed": spec.init_seed,
         "code_fingerprint": code, "config_fingerprint": cfg_fp}
    (d / "manifest.json").write_text(json.dumps(m))
    return d


def test_resume_and_duplicates_respect_partition():
    code = "abcdef0123456789" * 4
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        s1 = make_spec("FA_FL", 0, "seed1001", 42)
        s2 = make_spec("FA_FL", 0, "seed1002", 42)
        _fake_run(out, s1, code, "cfgA")
        assert find_existing(out, s1, code, "cfgA") is not None
        assert find_existing(out, s2, code, "cfgA") is None, "a seed1001 run satisfied seed1002"
        _fake_run(out, s2, code, "cfgB")
        assert pv.find_duplicate_specs(out, pattern="*/manifest.json") == {}
        # two focal arms with the same loss type are not duplicates either
        _fake_run(out, make_spec("FL_g2.0", 0, "seed1001", 42), code, "c")
        _fake_run(out, make_spec("FL_g2.69", 0, "seed1001", 42), code, "c")
        assert pv.find_duplicate_specs(out, pattern="*/manifest.json") == {}
        # a true duplicate is detected, and superseding it leaves the other partition alone
        d_new = _fake_run(out, s1, code, "cfgA2") if False else None
        dup_dir = out / "dupcopy"
        import shutil
        first = sorted(out.glob("*FA_FL__fold0__splitseed1001*"))[0]
        shutil.copytree(first, dup_dir)
        dupes = pv.find_duplicate_specs(out, pattern="*/manifest.json")
        assert len(dupes) == 1
        key = ("exp20_age60_repeated_partitions", "FA_FL", "seed1001", 0, 42, code)
        moved = pv.supersede_duplicate_specs(out, first.name, key)
        assert len(moved) == 1
        assert any(p.name.startswith("20261013-000000__exp20__FA_FL__fold0__splitseed1002")
                   for p in out.iterdir())


def test_arm_registry_maps_old_manifests():
    assert arm_from_loss("FocalLoss", {"gamma": 2.69}) == "FL_g2.69"
    assert arm_from_loss("FocalLoss", {"gamma": 3.0}) == "FL_g3.0"
    assert arm_from_loss("ClassBalanced", {"beta": 0.999, "gamma": 0.0}) == "CB_b0.999_ref"
    assert arm_from_loss("ClassBalanced", {"beta": 0.9999, "gamma": 0.0}) == "CB_b0.9999"
    assert arm_from_loss("FA_FL", {"gamma_base": 1.0, "lambda_val": 7.0}) == "FA_FL"
    assert arm_from_loss("FocalLoss", {"gamma": 5.0}) is None
    assert arm_from_manifest({"loss": {"type": "WCE", "params": {}}}) == "WCE"
    assert set(RESTRICTED_COHORT_ARMS) == set(ARMS)
    assert resolve("LDAM")["params"] == {"s": 30.0, "max_m": 0.5}


def test_all_round3_configs_expand():
    from src.config import CONFIG_DIR, load_experiment_config
    expected = {"exp20_age60_repeated_partitions.yaml": 225, "exp21_full_repeated_partitions.yaml": 175,
                "exp22_age60_init_seeds.yaml": 225, "exp23_full_init_seeds.yaml": 175,
                "exp24_age60_arch_resnet50.yaml": 45, "exp30_age60_gate_replicate.yaml": 2,
                "exp31_full_gate_replicate.yaml": 2}
    for name, n in expected.items():
        c = load_experiment_config(name)
        specs = expand_sweep(c)
        assert len(specs) == n, (name, len(specs))
        config_for_spec(c, specs[0])
    assert sorted(p.name for p in CONFIG_DIR.glob("exp*.yaml")) == sorted(expected)

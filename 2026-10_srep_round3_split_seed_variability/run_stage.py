#!/usr/bin/env python3
"""One entry point for every round-3 stage. The .bat files in scripts/ call this.

    python run_stage.py --option A --stage P0
    python run_stage.py --option B --stage P2
    python run_stage.py --option C --stage ALL
    python run_stage.py --option X --stage P6          # extras
    python run_stage.py --option B --stage P2 --dry-run

OPTIONS (they nest: everything A runs is the first part of B, B of C; with
--resume a later option skips runs an earlier option already finished)
  A  primary cohort; repeated partitions and init seeds for WCE and FA_FL only
  B  primary cohort; repeated partitions for all nine arms; init seeds WCE, FA_FL
  C  B plus the full cohort (seven arms) and init seeds for every arm, both cohorts
  X  extras for Reviewer 1: P5b retrained-null extension, P6 second architecture

STAGES
  P0  freeze and audit partitions (CPU, minutes)
  P1  unit tests, seed-control probe, gate + noise-floor runs (GPU, about 1.2 h; C 2.3 h)
  P2  repeated participant-level partitions (GPU, the long one)
  P3  fixed partition, five initialisation seeds (GPU)
  P4  analysis and summaries for the email (CPU, minutes)
  ALL P0 -> P4 in order, stopping at the first failed gate

P2 and P3 refuse to start unless P0 and P1 have passed (override: --force).
Everything printed is also written to console_logs/round3__<option>_<stage>__<time>.log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis" / "outputs"
PY = sys.executable

# Measured mean wall time per run on the RTX 3060 Laptop (exp10-exp15 and the
# 2026-08 full-cohort runs). ResNet-50 has not been measured.
HOURS_PER_RUN = {"age60": 0.29, "full": 0.52, "resnet50": 0.45}
PAIR = "WCE,FA_FL"

EXP = {"P2_age60": "exp20_age60_repeated_partitions", "P2_full": "exp21_full_repeated_partitions",
       "P3_age60": "exp22_age60_init_seeds", "P3_full": "exp23_full_init_seeds",
       "REP_age60": "exp30_age60_gate_replicate", "REP_full": "exp31_full_gate_replicate",
       "ARCH": "exp24_age60_arch_resnet50"}


def q(exp, *filters, kind="age60"):
    return {"type": "queue", "exp": exp, "filters": list(filters), "kind": kind}


def step(name, args, gate=True):
    return {"type": "cmd", "name": name, "args": args, "gate": gate}


def plan(option: str, stage: str):
    full = option == "C"
    env = step("environment check", ["tools/check_env.py"])
    env_gpu = step("environment check (GPU)", ["tools/check_env.py", "--gpu"])
    S = {}
    S["P0"] = [env, step("freeze and audit partitions", ["tools/p0_make_partitions.py", "--cohort", "both"])]
    p1 = [env_gpu, step("unit tests", ["tools/p1_unit_tests.py"]),
          step("seed-control probe", ["tools/p1_seed_control_probe.py"]),
          q(EXP["P3_age60"], "--arms", PAIR, "--folds", "0", "--seeds", "42"),
          q(EXP["REP_age60"]),
          step("gate and noise floor, primary cohort", ["analysis/r01_gate_and_noise_floor.py"])]
    if full:
        p1 += [q(EXP["P3_full"], "--arms", PAIR, "--folds", "0", "--seeds", "42", kind="full"),
               q(EXP["REP_full"], kind="full"),
               step("gate and noise floor, full cohort",
                    ["analysis/r01_gate_and_noise_floor.py", "--cohort", "full"])]
    S["P1"] = p1
    if option == "A":
        S["P2"] = [env_gpu, q(EXP["P2_age60"], "--arms", PAIR)]
        S["P3"] = [env_gpu, q(EXP["P3_age60"], "--arms", PAIR)]
    elif option == "B":
        S["P2"] = [env_gpu, q(EXP["P2_age60"], "--arms", PAIR), q(EXP["P2_age60"])]
        S["P3"] = [env_gpu, q(EXP["P3_age60"], "--arms", PAIR)]
    elif option == "C":
        S["P2"] = [env_gpu, q(EXP["P2_age60"], "--arms", PAIR), q(EXP["P2_age60"]),
                   q(EXP["P2_full"], "--arms", PAIR, kind="full"), q(EXP["P2_full"], kind="full")]
        S["P3"] = [env_gpu, q(EXP["P3_age60"], "--arms", PAIR), q(EXP["P3_full"], "--arms", PAIR, kind="full"),
                   q(EXP["P3_age60"]), q(EXP["P3_full"], kind="full")]
    p4 = [env, step("variability tables, primary cohort", ["analysis/r10_variability.py"], gate=False),
          step("test-label permutation, primary cohort", ["analysis/r20_test_label_permutation.py"], gate=False)]
    if full:
        p4.insert(2, step("variability tables, full cohort", ["analysis/r10_variability.py", "--cohort", "full"],
                          gate=False))
    S["P4"] = p4
    if option == "X":
        perm = ROOT.parent / "2026-09_permutation_null"
        S = {"P5a": [env, step("test-label permutation", ["analysis/r20_test_label_permutation.py"])],
             "P5b": [env_gpu, {"type": "external", "name": "retrained null, seeds 6-19 (70 runs)",
                               "cwd": str(perm), "args": ["run_permnull.py", "--seeds", "14",
                                                          "--first-seed", "6", "--resume"],
                               "dry_args": ["run_permnull.py", "--seeds", "14", "--first-seed", "6",
                                            "--dry-run"], "runs": 70, "kind": "age60"},
                     {"type": "external", "name": "null read-out", "cwd": str(perm),
                      "args": ["analysis/a22_permutation_null.py"], "dry_args": None, "runs": 0}],
             "P6": [env_gpu, q(EXP["ARCH"], "--arms", PAIR, kind="resnet50"),
                    step("architecture read-out", ["analysis/r30_architecture.py"], gate=False)],
             "P6all": [env_gpu, q(EXP["ARCH"], "--arms", PAIR, kind="resnet50"), q(EXP["ARCH"], kind="resnet50"),
                       step("architecture read-out", ["analysis/r30_architecture.py"], gate=False)]}
    if stage == "ALL":
        if option == "X":
            raise SystemExit("--stage ALL is not defined for the extras; run P5a, P5b, P6 separately")
        return [("P0", S["P0"]), ("P1", S["P1"]), ("P2", S["P2"]), ("P3", S["P3"]), ("P4", S["P4"])]
    if stage not in S:
        raise SystemExit(f"stage {stage} is not defined for option {option}; choose from {list(S)}")
    return [(stage, S[stage])]


# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", encoding="utf-8")
        self.path = path

    def __call__(self, msg: str = ""):
        line = f"{msg}"
        print(line, flush=True)
        self.fh.write(line + "\n"); self.fh.flush()


def run_cmd(args, log: Tee, cwd=None, env=None) -> int:
    log(f"$ {' '.join(str(a) for a in args)}")
    p = subprocess.Popen(args, cwd=cwd or ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        log(line.rstrip("\n"))
    return p.wait()


def remaining_runs(exp: str, filters, extra_cli) -> (int, set):
    """(planned, set of specs not yet COMPLETE) for a queue, using the runner's
    own expansion and its own resume match (spec, code fingerprint, config)."""
    sys.path.insert(0, str(ROOT))
    from src import provenance as pv
    from src.config import load_experiment_config, resolved_json
    from src.runner import (_apply_cli, build_arg_parser, config_for_spec, expand_sweep,
                            filter_specs, find_existing)
    args = build_arg_parser(exp).parse_args(list(filters) + list(extra_cli))
    base = _apply_cli(load_experiment_config(f"{exp}.yaml"), args)
    specs = filter_specs(expand_sweep(base), args)
    outdir = ROOT / "experiments" / exp / "outputs"
    code = pv.code_fingerprint()
    todo = {(exp, s) for s in specs
            if find_existing(outdir, s, code, pv.config_fingerprint(resolved_json(config_for_spec(base, s))))
            is None}
    return len(specs), todo


def gates_ok(stage: str, option: str, log: Tee) -> list:
    if stage not in ("P2", "P3"):
        return []
    bad = []
    audit = ROOT / "partitions" / "P0_AUDIT.md"
    if not audit.exists() or "- PASS:" not in audit.read_text(encoding="utf-8"):
        bad.append("P0 has not passed (partitions/P0_AUDIT.md)")
    for name, key, want in [("p1_unit_tests.json", "n_failed", 0),
                            ("p1_seed_control.json", "verdict", "PASS"),
                            ("p1_gate_age60_cdr.json", "status", "PASS")] + (
            [("p1_gate_full.json", "status", "PASS")] if option == "C" else []):
        f = OUT / name
        if not f.exists():
            bad.append(f"{name} missing: run stage P1 first")
            continue
        got = json.loads(f.read_text(encoding="utf-8")).get(key)
        if name.startswith("p1_gate") and got == "REVIEW":
            log(f"  NOTE: {name} is REVIEW: the rerun differs from the published run by more than the "
                f"same-seed noise floor. Not blocking; see analysis/outputs/{name[:-5]}.md")
            continue
        if got != want:
            bad.append(f"{name}: {key} is {got!r}, needs {want!r}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--option", required=True, choices=["A", "B", "C", "X"])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--dry-run", action="store_true", help="show what would run; train nothing")
    ap.add_argument("--force", action="store_true", help="start P2/P3 even if a P0/P1 gate has not passed")
    ap.add_argument("--data-root", default=None, help="override data.root")
    ap.add_argument("--sandbox", action="store_true",
                    help="TESTING ONLY: synthetic data, 2 epochs, 64 px, no pretrained weights, CPU")
    args = ap.parse_args()

    # Windows consoles default to cp1252; never let a character the console cannot
    # show crash a 15-hour queue. Children write UTF-8; the parent replaces anything
    # its console cannot print.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:                                      # noqa: BLE001
            pass
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = Tee(ROOT / "console_logs" / f"round3__{args.option}_{args.stage}__{stamp}.log")
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONIOENCODING"] = "utf-8"
    queue_cli = ["--isolate", "--resume", "--console", "progress"]
    extra = []
    if args.data_root:
        extra += ["--data-root", args.data_root]
    if args.sandbox:
        extra += ["--epochs", "2", "--warmup-epochs", "1", "--image-size", "64", "--no-pretrained",
                  "--num-workers", "0", "--batch-size", "16", "--device", "cpu"]
        env["ROUND3_ALLOW_SMOKE"] = "1"

    stages = plan(args.option, args.stage)
    log(f"ROUND 3  option {args.option}  stage {args.stage}  {'DRY RUN' if args.dry_run else ''}")
    log(f"tree {ROOT}")
    log(f"log  {log.path}")
    t0, failures = time.time(), []

    for sname, steps in stages:
        log(""); log("=" * 78); log(f"STAGE {sname}"); log("=" * 78)
        bad = gates_ok(sname, args.option, log)
        if bad:
            for b in bad:
                log(f"  GATE: {b}")
            if not args.force and not args.dry_run:
                log(f"STOP: stage {sname} needs the gates above. Run the earlier stage(s), or add --force.")
                return 3
        total_h, counted = 0.0, set()
        for st in steps:
            if st["type"] == "queue":
                planned, todo = remaining_runs(st["exp"], st["filters"], extra)
                new = todo - counted          # a later, wider queue repeats an earlier one's specs
                counted |= todo
                hrs = len(new) * HOURS_PER_RUN[st["kind"]]
                total_h += hrs
                log(f"-- queue {st['exp']} {' '.join(st['filters'])}: {planned} planned, {len(todo)} not yet "
                    f"done, {len(new)} new in this stage, about {hrs:.1f} GPU-hours")
                cmd = [PY, f"experiments/{st['exp']}/run.py"] + st["filters"] + extra
                cmd += ["--dry-run"] if args.dry_run else queue_cli
                rc = run_cmd(cmd, log, env=env)
                if rc == 2 or (args.dry_run and rc != 0):
                    failures.append(f"{sname}: queue {st['exp']} could not start (exit {rc})")
                    log("STOP: the queue refused to start."); return 2
                if rc != 0:
                    failures.append(f"{sname}: queue {st['exp']} finished with failed run(s)")
            elif st["type"] == "external":
                log(f"-- {st['name']} (in {st['cwd']})")
                if not Path(st["cwd"]).is_dir():
                    failures.append(f"{sname}: {st['cwd']} not found"); log("  folder not found"); return 2
                a = st["dry_args"] if args.dry_run else st["args"]
                if a is None:
                    log("  (skipped in dry run)"); continue
                total_h += st["runs"] * HOURS_PER_RUN.get(st.get("kind", "age60"), 0)
                rc = run_cmd([PY] + a, log, cwd=st["cwd"], env=env)
                if rc != 0:
                    failures.append(f"{sname}: {st['name']} exit {rc}")
            else:
                log(f"-- {st['name']}")
                a = list(st["args"])
                if args.sandbox and a[0] == "tools/check_env.py":
                    a = ["tools/check_env.py", "--allow-version-mismatch"]
                if args.data_root and a[0] in ("tools/check_env.py", "tools/p0_make_partitions.py",
                                               "tools/p1_seed_control_probe.py"):
                    a += ["--data-root", args.data_root]
                if args.sandbox and a[0] == "tools/p1_seed_control_probe.py":
                    a += ["--no-pretrained", "--image-size", "64", "--num-workers", "2"]
                if args.dry_run and a[0] not in ("tools/check_env.py", "tools/p1_unit_tests.py"):
                    log(f"  (dry run: would run {' '.join(a)})"); continue
                rc = run_cmd([PY] + a, log, env=env)
                if rc != 0:
                    failures.append(f"{sname}: {st['name']} exit {rc}")
                    if st["gate"]:
                        log(f"STOP: '{st['name']}' failed and later steps depend on it.")
                        return 2
        log(f"stage {sname}: about {total_h:.1f} GPU-hours of training still to run before this stage is complete"
            if args.dry_run else f"stage {sname} done")

    log(""); log(f"finished in {(time.time() - t0) / 60:.1f} min")
    for f in failures:
        log(f"  FAILURE: {f}")
    log("ALL STEPS OK" if not failures else "SOME STEPS FAILED (see above)")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

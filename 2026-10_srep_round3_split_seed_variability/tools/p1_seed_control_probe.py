#!/usr/bin/env python3
"""P1 test. What exactly does the initialisation seed control? Measured, not asserted.

No training. A few minutes on CPU or GPU. Uses the real data, the real P0 fold 0
of the primary cohort, and the SAME functions the runner uses, in the same order
(set_all_seeds -> make_dataloader_rng -> build_dataloaders -> build_model).

    python tools/p1_seed_control_probe.py
    python tools/p1_seed_control_probe.py --config exp22_age60_init_seeds.yaml --seeds 42 88

For seeds (a, a, b) it records a SHA-256 of:
  head        the classifier head's initial weights
  backbone    the backbone's initial weights (ImageNet; expected identical for all seeds)
  dropout     a dropout mask drawn right after model construction
  order       the first training batch's sample order (eval transform, so order only)
  aug_fixed   the first batch with augmentation ON but sample order FIXED (shuffle off),
              through the real worker processes: isolates the augmentation stream
  batch       the first real training batch (order + augmentation, real loader)
  epoch2      the first batch of the second epoch (must differ from epoch 1)

PASS requires: every quantity identical for a and a; head, dropout, order,
aug_fixed and batch different for a and b; backbone identical across all three.
The report is the evidence for the Methods sentence defining "initialisation".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src import partitions as P  # noqa: E402
from src.cohort import apply_cohort_filter  # noqa: E402
from src.config import load_experiment_config  # noqa: E402
from src.data import DementiaDataset, build_dataloaders, build_transforms, scan_dataset  # noqa: E402
from src.gpu import shutdown_dataloaders  # noqa: E402
from src.model_zoo import build_model  # noqa: E402
from src.seeding import make_dataloader_rng, seed_worker, set_all_seeds  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "analysis" / "outputs"


def sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def sha_module(m: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def probe(seed: int, df, splits, cfg) -> dict:
    set_all_seeds(seed, cfg["deterministic"], cfg["strict_deterministic"])
    gen, wif = make_dataloader_rng(seed)
    loaders = build_dataloaders(df, splits, cfg, gen, wif)
    model = build_model(cfg, num_classes=len(cfg["data"]["new_classes"]))
    out = {"seed": seed, "head": sha_module(model.classifier), "backbone": sha_module(model.model)}
    drop = [m for m in model.classifier if isinstance(m, torch.nn.Dropout)][0]
    drop.train()
    with torch.no_grad():
        out["dropout"] = sha_tensor(drop(torch.ones(1, cfg["model"]["head_hidden"])) != 0)

    it = iter(loaders["train"])
    xb, yb = next(it)
    out["batch"] = sha_tensor(xb)
    del it
    it2 = iter(loaders["train"])
    xb2, _ = next(it2)
    out["epoch2"] = sha_tensor(xb2)
    del it2
    shutdown_dataloaders(list(loaders.values()))

    tfs = build_transforms(cfg["data"]["image_size"])
    frame = df.iloc[splits["train"]]
    bs, nw = cfg["train"]["batch_size"], cfg["train"]["num_workers"]
    g_order = torch.Generator(); g_order.manual_seed(seed)
    order_loader = DataLoader(DementiaDataset(frame, tfs["test"]), batch_size=bs, shuffle=True,
                              num_workers=0, generator=g_order)
    xo, yo = next(iter(order_loader))
    out["order"] = sha_tensor(xo)
    out["order_labels_match_real_batch"] = bool(torch.equal(yo, yb))
    g_aug = torch.Generator(); g_aug.manual_seed(seed)
    aug_loader = DataLoader(DementiaDataset(frame, tfs["train"]), batch_size=bs, shuffle=False,
                            num_workers=nw, generator=g_aug,
                            worker_init_fn=seed_worker if nw > 0 else None)
    xa, _ = next(iter(aug_loader))
    out["aug_fixed"] = sha_tensor(xa)
    noaug = next(iter(DataLoader(DementiaDataset(frame, tfs["test"]), batch_size=bs, shuffle=False,
                                 num_workers=0)))[0]
    out["augmentation_changes_pixels"] = not torch.equal(xa, noaug)
    del aug_loader, order_loader
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp22_age60_init_seeds.yaml")
    ap.add_argument("--seeds", type=int, nargs=2, default=[42, 88], metavar=("A", "B"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="offline tests only")
    ap.add_argument("--image-size", type=int, default=None, help="tests only")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = args.num_workers
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.image_size:
        cfg["data"]["image_size"] = [args.image_size, args.image_size]
    cfg["split"]["partition"] = cfg["sweep"]["splits"][0]
    cfg["split"]["fold"] = 0

    df = scan_dataset(cfg["data"]["root"], cfg["data"]["original_classes"], cfg["data"]["class_map"])
    df, _ = apply_cohort_filter(df, cfg)
    splits, pinfo = P.splits_for_run(df, cfg)

    a, b = args.seeds
    runs = [probe(a, df, splits, cfg), probe(a, df, splits, cfg), probe(b, df, splits, cfg)]
    r1, r2, r3 = runs
    keys = ["head", "backbone", "dropout", "order", "aug_fixed", "batch", "epoch2"]
    checks = []
    for k in keys:
        checks.append((f"{k}: same seed gives the same value", r1[k] == r2[k]))
    for k in ["head", "dropout", "order", "aug_fixed", "batch"]:
        checks.append((f"{k}: a different seed gives a different value", r1[k] != r3[k]))
    if cfg["model"]["pretrained"]:
        checks.append(("backbone: identical across seeds (ImageNet weights, not re-initialised)",
                       r1["backbone"] == r3["backbone"]))
    checks.append(("epoch 2 reshuffles (first batch differs from epoch 1)", r1["batch"] != r1["epoch2"]))
    checks.append(("augmentation changes pixels", r1["augmentation_changes_pixels"]))
    checks.append(("order probe sees the same sample order as the real loader",
                   r1["order_labels_match_real_batch"]))
    ok = all(v for _, v in checks)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "config": args.config, "partition": pinfo.get("label"), "fold": 0,
               "pretrained": cfg["model"]["pretrained"], "num_workers": cfg["train"]["num_workers"],
               "torch": torch.__version__, "runs": runs,
               "checks": [{"check": c, "pass": bool(v)} for c, v in checks],
               "verdict": "PASS" if ok else "FAIL"}
    (OUT / "p1_seed_control.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = ["# P1 seed-control probe", "",
             f"Config {args.config}, partition {pinfo.get('label')}, fold 0, seeds {a}, {a}, {b}, "
             f"num_workers {cfg['train']['num_workers']}, pretrained {cfg['model']['pretrained']}.", "",
             "| quantity | seed a (run 1) | seed a (run 2) | seed b |", "|---|---|---|---|"]
    for k in keys:
        lines.append(f"| {k} | {r1[k]} | {r2[k]} | {r3[k]} |")
    lines += ["", "| check | result |", "|---|---|"]
    lines += [f"| {c} | {'PASS' if v else 'FAIL'} |" for c, v in checks]
    lines += ["", f"Verdict: **{payload['verdict']}**", "",
              "Reading: the seed controls the classifier head's starting weights, the dropout masks, "
              "the training-sample order and the augmentation draws (through the seeded DataLoader "
              "generator and worker seeding). The backbone starts from the same ImageNet weights for "
              "every seed."]
    (OUT / "p1_seed_control.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Round 3 (Scientific Reports c2393356): build the figure folder for the revised manuscript.

What it does
  1. Draws the three figures the round-3 evidence needs, in the house style of
     sept_images/code/make_all_figures.py (same fonts, colours, labels):
       new_round3/fig_null_perclass_19rep      replaces the 5-replicate fig_null_perclass
       new_round3/fig_partition_seed_spread    regenerated partitions and seeds (replaces fig_variance in the main text)
       new_round3/fig_age_confound_composition training vs test composition (registered analysis t21)
     Each is written as 300-dpi PNG and as vector PDF.
  2. COPIES (never moves) the unchanged 30 Sep figures from sept_images/figures into
     unchanged_30sep/, and verifies every copy byte for byte (MD5).
  3. Copies the superseded originals it reviewed into _reviewed_not_used/ (outside the upload folder).
  4. Writes FIGURE_MANIFEST.csv (file, LaTeX label, status, source, MD5) next to this script's folder.

Every number drawn is read from an existing analysis output. Nothing is re-estimated, except the
19 permuted-label replicates, which are recomputed with the published function
2026-09_instrumented_arms/analysis/a23_protocol_audit.py:null_replicates (the same call as
tools/b17_null_19_perclass.py); the script stops if they disagree with B17_NULL_19_PERCLASS.csv.

Read-only on every other folder. Writes only inside 2026-11_srep_round3_figures/.

Usage (alzheimers env, from anywhere):
    python 2026-11_srep_round3_figures/code/make_round3_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent          # .../2026-11_srep_round3_figures/code
BASE = HERE.parent                               # .../2026-11_srep_round3_figures
ROOT = BASE.parent                               # .../Alzheimers
ARMS = ROOT / "2026-09_instrumented_arms"
NULL_TREE = ROOT / "2026-09_permutation_null"
R3 = ROOT / "2026-10_srep_round3_split_seed_variability" / "analysis" / "outputs"
SEPT = ROOT / "sept_images" / "figures"
T23 = ARMS / "analysis" / "outputs" / "t23_protocol_audit_long.csv"
T21 = ARMS / "analysis" / "outputs" / "t21_age_confound.csv"

FIG = BASE / "overleaf" / "figures"
NEW = FIG / "new_round3"
OLD = FIG / "unchanged_30sep"
NOTUSED = BASE / "_reviewed_not_used"

# ---------------------------------------------------------------- house style (copied from make_all_figures.py)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
                     "pdf.fonttype": 42})
LABEL = {"WCE": "WCE", "LDAM": "LDAM", "CB": "CB", "FL137": "FL ($\\gamma$=1.37)", "FL200": "FL ($\\gamma$=2.0)",
         "FL269": "FL ($\\gamma$=2.69)", "FL300": "FL ($\\gamma$=3.0)", "FAFL": "FA-FL", "UNW": "Unweighted ref."}
ORDER = ["WCE", "LDAM", "CB", "FL137", "FL200", "FL269", "FL300", "FAFL", "UNW"]   # same order as fig_floors
T23KEY = {"Weighted CE": "WCE", "LDAM": "LDAM", "Class-Balanced": "CB", "Focal g=1.37": "FL137", "Focal g=2.00": "FL200",
          "Focal g=2.69": "FL269", "Focal g=3.00": "FL300", "FA-FL": "FAFL", "Class-Balanced [exp15]": "UNW"}
R10KEY = {"WCE": "WCE", "LDAM": "LDAM", "CB_b0.9999": "CB", "FL_g1.37": "FL137", "FL_g2.0": "FL200",
          "FL_g2.69": "FL269", "FL_g3.0": "FL300", "FA_FL": "FAFL", "CB_b0.999_ref": "UNW"}
CLASSES = [("f1_NonDem", "CDR 0"), ("f1_VeryMild", "CDR 0.5"), ("f1_Dem", "CDR $\\geq$ 1")]


def stop(msg: str) -> None:
    sys.exit(f"STOP: {msg}")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def save(fig, folder: Path, stem: str) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = [folder / f"{stem}.png", folder / f"{stem}.pdf"]
    for p in out:
        fig.savefig(p)
    plt.close(fig)
    print("  wrote", out[0].relative_to(BASE), "and .pdf")
    return out


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


# ---------------------------------------------------------------- inputs
def load_inputs():
    for p in (ARMS, NULL_TREE, R3, SEPT, T23, T21):
        if not p.exists():
            stop(f"{p} not found")
    t23 = pd.read_csv(T23)
    t23 = t23[(t23.cohort == "restricted") & (t23.unit == "participant")]
    acc = t23[(t23.requirement == "R1") & (t23.metric == "accuracy")]
    arm_acc = {T23KEY[a]: float(v) for a, v in zip(acc.arm, acc.arm_value)}
    acc_ci = {T23KEY[a]: (float(l), float(h)) for a, l, h in zip(acc.arm, acc.ci_low, acc.ci_high)}
    constant = float(acc.reference_value.iloc[0])
    meta = t23[(t23.requirement == "R4") & (t23.metric == "macro_f1") & (t23.reference == "META age+sex+eTIV+nWBV")]
    meta_floor = float(meta.reference_value.iloc[0])
    meta_ci = {T23KEY[a]: (float(l), float(h)) for a, l, h in zip(meta.arm, meta.ci_low, meta.ci_high)}
    # these intervals are the ones drawn in fig_floors (c, d): all include zero except LDAM against metadata (below)
    if not all(l < 0 < h for l, h in acc_ci.values()):
        stop("an accuracy-vs-constant interval excludes zero on the published partition")
    if [k for k, (l, h) in meta_ci.items() if not l < 0 < h] != ["LDAM"] or meta_ci["LDAM"][1] >= 0:
        stop("metadata intervals changed: expected only LDAM to exclude zero, below the floor")
    r2 = t23[t23.requirement == "R2"]
    arm_val = {(T23KEY[a], m): float(v) for a, m, v in zip(r2.arm, r2.metric, r2.arm_value)}

    sys.path.insert(0, str(ARMS))
    import analysis.a23_protocol_audit as a23  # the published implementation
    null, excluded, n_runs = a23.null_replicates(NULL_TREE)
    null = null[null["unit"] == "participant"].sort_values("perm_seed")
    if sorted(null.perm_seed.unique().tolist()) != list(range(1, 20)) or n_runs != 95:
        stop(f"expected 19 null seeds x 5 folds, got seeds {sorted(null.perm_seed.unique())}, runs {n_runs}, excluded {excluded}")

    b17 = pd.read_csv(R3 / "B17_NULL_19_PERCLASS.csv")
    lab = {"macro-F1": "macro_f1", "F1 CDR 0": "f1_NonDem", "F1 CDR 0.5": "f1_VeryMild", "F1 CDR >= 1": "f1_Dem"}
    for _, r in b17.iterrows():
        q = lab[r.metric]
        nv = null[q].to_numpy(float)
        if not (close(nv.min(), r.null_min_19, 1e-9) and close(nv.max(), r.null_max_19, 1e-9)
                and close(nv.mean(), r.null_mean_19, 1e-9) and close(nv.std(ddof=1), r.null_sd_19, 1e-9)):
            stop(f"null recomputation disagrees with B17 for {r.metric}")
        if not close(arm_val[(T23KEY[r.arm], q)], r.arm_value, 1e-6):
            stop(f"arm value disagrees with B17 for {r.arm} {r.metric}")
    acc_null = null["accuracy"].to_numpy(float)
    if not (close(acc_null.min(), 30.72, 0.006) and close(acc_null.max(), 49.40, 0.006)):
        stop(f"null accuracy range {acc_null.min():.3f} to {acc_null.max():.3f} is not the 30.72 to 49.40 in the evidence register")
    if not (close(constant, 51.2048, 1e-3) and close(meta_floor, 0.5178, 1e-3)):
        stop(f"floors changed: constant {constant}, metadata {meta_floor}")
    print(f"  inputs OK: 19 null replicates (95 runs) match B17; constant {constant:.2f}%, metadata floor {meta_floor:.4f}")

    pooled = pd.read_csv(R3 / "r10_age60_cdr_pooled.csv")
    pooled = pooled[pooled.arch == "efficientnet_b0"].copy()
    pooled["key"] = pooled.arm.map(R10KEY)
    const = pd.read_csv(R3 / "r10_age60_cdr_constant.csv")
    const = const[const.source == "P2"].copy()
    const["key"] = const.arm.map(R10KEY)
    t21 = pd.read_csv(T21)
    return dict(arm_acc=arm_acc, acc_ci=acc_ci, meta_ci=meta_ci, arm_val=arm_val, constant=constant, meta_floor=meta_floor, null=null,
                pooled=pooled, const=const, t21=t21)


# ---------------------------------------------------------------- figure 1: known answers + per-class null, 19 replicates
def fig_null_19(D) -> list[Path]:
    null = D["null"]
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.45, wspace=0.55)
    top = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])]
    bot = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    arms = ORDER[::-1]
    y = np.arange(len(arms))
    letters = iter("abcde")

    def panel(ax, q, values, xlim, xlabel, title, floor=None, floor_lab=None, ylabels=True, ci=None):
        nv = null[q].to_numpy(float)
        ax.axvspan(nv.min(), nv.max(), color=GRID, zorder=0)
        ax.axvline(nv.mean(), color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
        if floor is not None:
            ax.axvline(floor, color=INK, lw=1.1, zorder=2)
            ax.text(floor, len(arms) - 0.35, floor_lab, fontsize=6.8, color=INK, ha="left", va="bottom")
        n_out = 0
        for yi, a in zip(y, arms):
            v = values[a]
            above = v > nv.max()
            n_out += above
            if ci is None:   # panels c to e: colour by the permuted-label rule
                ax.plot(v, yi, "o", ms=5.5, color=ORANGE if above else BLUE, mec="white", mew=1, zorder=3)
            else:            # panels a, b: neutral marker with the interval of the difference from the floor
                lo, hi = ci[a]
                ax.hlines(yi, floor + lo, floor + hi, color=MUTED, lw=1.6, capstyle="round", zorder=2)
                ax.plot(v, yi, "o", ms=5, color=INK, mec="white", mew=1, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[a] for a in arms] if ylabels else [])
        ax.set_ylim(-0.6, len(arms) + 0.3)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{next(letters)}   {title}", loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        return n_out

    acc_vals = {a: D["arm_acc"][a] for a in ORDER}
    mf1_vals = {a: D["arm_val"][(a, "macro_f1")] for a in ORDER}
    n_a = panel(top[0], "accuracy", acc_vals, (25, 72), "Participant-level accuracy (%)", "Accuracy",
                D["constant"], " constant predictor", ci=D["acc_ci"])
    n_b = panel(top[1], "macro_f1", mf1_vals, (0.15, 0.70), "Participant-level macro-F1", "Macro-F1",
                D["meta_floor"], " metadata model", ylabels=False, ci=D["meta_ci"])
    counts = [n_a, n_b]
    for ax, (q, title), yl in zip(bot, CLASSES, (True, False, False)):
        vals = {a: D["arm_val"][(a, q)] for a in ORDER}
        counts.append(panel(ax, q, vals, (0, 0.8), "Participant-level F1", title, ylabels=yl))
    legend = [Line2D([], [], color=GRID, lw=6, label="19 permuted-label pipelines, observed range"),
              Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 2)), label="their mean"),
              Line2D([], [], color=INK, lw=1.1, label="reference floor (a, b)"),
              Line2D([], [], marker="o", color=MUTED, mfc=INK, mec="white", lw=1.6,
                     label="objective, 95% interval of its difference from the floor (a, b)"),
              Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", label="objective above all 19 (c to e)"),
              Line2D([], [], marker="o", ls="", color=BLUE, mec="white", label="objective not above all 19 (c to e)")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    # the counts quoted in the manuscript (E14): accuracy 9, macro-F1 8, CDR0 9, CDR0.5 7, CDR>=1 6
    counts = [int(c) for c in counts]
    if counts != [9, 8, 9, 7, 6]:
        stop(f"objectives above all 19 replicates per panel = {counts}, expected [9, 8, 9, 7, 6]")
    nv_a, nv_b = null["accuracy"].to_numpy(float), null["macro_f1"].to_numpy(float)
    if not (nv_a.max() < D["constant"] and nv_b.max() < D["meta_floor"]):
        stop("a permuted-label pipeline reached a floor; the known-answer statement would be false")
    print(f"  fig_null_perclass_19rep: objectives above all 19 per panel {counts}; "
          f"null max accuracy {nv_a.max():.2f} < {D['constant']:.2f}; null max macro-F1 {nv_b.max():.4f} < {D['meta_floor']:.4f}")
    return save(fig, NEW, "fig_null_perclass_19rep")


# ---------------------------------------------------------------- figure 2: regenerated partitions and seeds
def stack_offsets(values, step):
    """Small vertical offsets so identical values do not hide each other."""
    out, seen = [], {}
    for v in values:
        k = round(v, 6)
        n = seen.get(k, 0)
        seen[k] = n + 1
        out.append(((n + 1) // 2) * step * (1 if n % 2 else -1) if n else 0.0)
    return np.array(out)


def fig_partitions(D) -> list[Path]:
    P = D["pooled"]
    reg = P[P.source == "P2"]
    seeds = P[P.source == "P3"]
    pub = P[P.source == "published"].set_index("key")
    exc = {(k, p): bool(e) for k, p, e in zip(D["const"].key, D["const"].partition, D["const"].excludes_zero)}
    if sum(exc.values()) != 6 or len(exc) != 45:
        stop(f"expected 6 of 45 regenerated pairs above the constant, got {sum(exc.values())} of {len(exc)}")
    if len(reg) != 45 or len(seeds) != 10 or len(pub) != 9:
        stop(f"unexpected row counts: regenerated {len(reg)}, seeds {len(seeds)}, published {len(pub)}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True)
    arms = ORDER[::-1]
    y = np.arange(len(arms))
    for ax, (col, xl, letter) in zip(axes, (("pt_accuracy", "Participant-level accuracy (%)", "a   Accuracy"),
                                             ("pt_macro_f1", "Participant-level macro-F1", "b   Macro-F1"))):
        for yi, a in zip(y, arms):
            r = reg[reg.key == a].sort_values("partition")
            v = r[col].to_numpy(float)
            off = stack_offsets(v, 0.10)
            cols = [ORANGE if (col == "pt_accuracy" and exc[(a, p)]) else BLUE for p in r.partition]
            ax.scatter(v, yi + 0.16 + off, s=18, c=cols, edgecolors="white", linewidths=0.6, zorder=3)
            ax.plot([v.mean()] * 2, [yi + 0.02, yi + 0.30], color=BLUE, lw=1.4, zorder=2)
            s = seeds[seeds.key == a]
            if len(s):
                sv = s[col].to_numpy(float)
                ax.scatter(sv, yi - 0.18 + stack_offsets(sv, 0.10), s=16, marker="s", facecolors="white",
                           edgecolors=MUTED, linewidths=0.9, zorder=3)
            ax.plot(float(pub.loc[a, col]), yi, "D", ms=4.2, color=INK, zorder=4)
        if col == "pt_accuracy":
            ax.axvline(D["constant"], color=INK, lw=1.1, zorder=1)
            ax.text(D["constant"], len(arms) - 0.45, " constant predictor", fontsize=6.8, ha="left", va="bottom")
            ax.set_xlim(49, 64)
        else:
            ax.set_xlim(0.38, 0.62)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[a] for a in arms])
        ax.set_ylim(-0.6, len(arms) - 0.1)
        ax.set_xlabel(xl)
        ax.set_title(letter, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    legend = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", label="regenerated partition (5 per objective)"),
              Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", label="above the constant, interval excluding zero"),
              Line2D([], [], color=BLUE, lw=1.4, label="mean of the five partitions"),
              Line2D([], [], marker="s", ls="", mfc="white", mec=MUTED, label="initialization seed, published partition"),
              Line2D([], [], marker="D", ls="", color=INK, label="published partition, seed 42")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    # checks against Table tab:regenerated and E10
    g = reg.groupby("key")
    chk = {"WCE": (57.47, 3.20), "FAFL": (57.47, 3.20), "LDAM": (56.51, 1.83), "FL300": (55.78, 3.85)}
    for k, (m, sd) in chk.items():
        v = g.get_group(k)["pt_accuracy"]
        if not (close(v.mean(), m, 0.006) and close(v.std(ddof=1), sd, 0.006)):
            stop(f"{k} partition mean/SD {v.mean():.3f}/{v.std(ddof=1):.3f} disagree with the table")
    sd_seed = seeds.groupby("key")["pt_accuracy"].std(ddof=1)
    if not (close(sd_seed["WCE"], 1.04, 0.006) and close(sd_seed["FAFL"], 1.08, 0.006)):
        stop(f"seed SDs {sd_seed.to_dict()} disagree with E10")
    sds = g["pt_accuracy"].std(ddof=1)
    print(f"  fig_partition_seed_spread: partition accuracy SD {sds.min():.2f} to {sds.max():.2f}; "
          f"seed SD WCE {sd_seed['WCE']:.2f}, FA-FL {sd_seed['FAFL']:.2f}; orange points {sum(exc.values())}")
    return save(fig, NEW, "fig_partition_seed_spread")


# ---------------------------------------------------------------- figure 3: training vs test composition (t21)
def fig_age_confound(D) -> list[Path]:
    t = D["t21"].copy()
    key = {"Weighted CE": "WCE", "LDAM": "LDAM", "Class-Balanced": "CB", "Focal g=3.00": "FL300", "FA-FL": "FAFL"}
    t["key"] = t.arm.map(key)
    if t.key.isna().any() or len(t) != 5 or not t.registered.all():
        stop("t21 rows are not the five registered objectives")
    P = D["pooled"]
    p0 = P[(P.source == "published") & (P.key == "WCE")].iloc[0]
    n0, n1, n2 = (int(p0[f"img_n_c{c}"]) for c in range(3))
    img_const_restricted = 100.0 * n0 / (n0 + n1 + n2)
    img_const_full = 77.77  # stated in the manuscript (Discriminative Performance paragraph)
    arms = [a for a in ORDER if a in set(t.key)][::-1]
    y = np.arange(len(arms))
    t = t.set_index("key")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for yi, a in zip(y, arms):
        r = t.loc[a]
        a1.plot([r.b_train_full_test_age60, r.a_train_full_test_full], [yi, yi], color=GRID, lw=2, zorder=1)
        a1.plot(r.a_train_full_test_full, yi, "o", ms=5.5, color=GREY, mec="white", mew=1, zorder=3)
        a1.plot(r.b_train_full_test_age60, yi + 0.12, "s", ms=5, mfc="white", mec=MUTED, mew=1.1, zorder=3)
        a1.plot(r.c_train_age60_test_age60, yi - 0.12, "o", ms=5.5, color=BLUE, mec="white", mew=1, zorder=3)
        a2.hlines(yi, r.ci_low, r.ci_high, color=BLUE, lw=2, capstyle="round")
        a2.plot(r.c_minus_b, yi, "o", ms=5, color=BLUE, mec="white", mew=1)
    for x, lab in ((img_const_restricted, " constant, restricted"), (img_const_full, " constant, full")):
        a1.axvline(x, color=INK, lw=1.0, ls=(0, (3, 2)), zorder=0)
        a1.text(x, len(arms) - 0.5, lab, fontsize=6.6, ha="left", va="bottom")
    a2.axvline(0, color=MUTED, lw=1, ls=(0, (3, 2)))
    for ax in (a1, a2):
        ax.set_yticks(y)
        ax.set_ylim(-0.6, len(arms) - 0.1)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    a1.set_yticklabels([LABEL[a] for a in arms])
    a2.set_yticklabels([])
    a1.set_xlim(44, 82)
    a1.set_xlabel("Image-level accuracy (%)")
    a2.set_xlabel("Trained on restricted minus trained on full\n(accuracy on the restricted cohort, points)")
    a1.set_title("a   Where the accuracy comes from", loc="left")
    a2.set_title("b   Effect of the training cohort", loc="left")
    legend = [Line2D([], [], marker="o", ls="", color=GREY, mec="white", label="trained full, tested full"),
              Line2D([], [], marker="s", ls="", mfc="white", mec=MUTED, label="trained full, tested restricted"),
              Line2D([], [], marker="o", ls="", color=BLUE, mec="white", label="trained restricted, tested restricted")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    amb = t.test_composition_effect_a_minus_b
    if not (close(amb.min(), 25.24, 0.01) and close(amb.max(), 26.62, 0.01)):
        stop(f"a minus b range {amb.min():.2f} to {amb.max():.2f} disagrees with the manuscript text")
    if not ((t.ci_low < 0) & (t.ci_high > 0)).all():
        stop("a c-minus-b interval excludes zero; the manuscript sentence would be false")
    if not (close(t.c_minus_b.min(), -0.95, 0.006) and close(t.c_minus_b.max(), 2.37, 0.006)):
        stop("c minus b range disagrees with the manuscript text")
    print(f"  fig_age_confound_composition: a-b {amb.min():.2f} to {amb.max():.2f}; c-b {t.c_minus_b.min():.2f} "
          f"to {t.c_minus_b.max():.2f}, all intervals include 0; restricted image-level constant {img_const_restricted:.2f}%")
    return save(fig, NEW, "fig_age_confound_composition")


# ---------------------------------------------------------------- copies
UNCHANGED = [  # (source in sept_images/figures, LaTeX label, note)
    ("fig_augmentation_CDR_ge1.png", "fig:augmentation_panel_demented",
     "byte-identical to the root-level augmentation_panel_Demented.png the 30 Sep LaTeX includes"),
    ("fig_floors.png", "fig:floors", ""),
    ("fig_roc_full.png", "fig:curves (a)", ""),
    ("fig_ap_ci_full.png", "fig:curves (b)", ""),
    ("fig_reliability_full.png", "fig:reliability", ""),
    ("fig_gamma_ladder.png", "fig:gamma_ladder", ""),
    ("fig_confusion_full.png", "fig:confusion_pooled", ""),
    ("fig_variance_decomposition.png", "fig:variance",
     "superseded in the main text by fig_partition_seed_spread; kept for the Supplementary Information option"),
]
NOT_USED = [  # (source, new name, reason)
    (SEPT / "fig_null_perclass.png", "SUPERSEDED_fig_null_perclass_5rep.png",
     "five-replicate null; replaced by fig_null_perclass_19rep"),
    (R3 / "r10_age60_cdr_strip.png", "DIAGNOSTIC_r10_partition_strip.png",
     "analysis diagnostic (internal arm names, no constant line); redrawn as fig_partition_seed_spread"),
    (ARMS / "analysis" / "outputs" / "f21_age_confound.png", "DIAGNOSTIC_f21_age_confound_bars.png",
     "analysis diagnostic (title inside plot, no intervals); redrawn as fig_age_confound_composition"),
]


def copy_verified(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    h_src, h_dst = md5(src), md5(dst)
    if h_src != h_dst:
        stop(f"copy of {src} is not identical")
    return h_dst


def main() -> int:
    if not BASE.name.startswith("2026-11_srep_round3_figures"):
        stop(f"script must live in 2026-11_srep_round3_figures/code, found {BASE}")
    D = load_inputs()
    rows = []
    print("figures")
    for fn, label, status, src in ((fig_null_19, "fig:null_perclass", "regenerated (19 replicates)",
                                    "a23.null_replicates on 2026-09_permutation_null; t23 R1, R2, R4; B17 check"),
                                   (fig_partitions, "fig:partition_seed_spread", "new",
                                    "r10_age60_cdr_pooled.csv, r10_age60_cdr_constant.csv"),
                                   (fig_age_confound, "fig:age_confound", "new",
                                    "t21_age_confound.csv (registered a21); r10 image counts for the restricted constant")):
        for p in fn(D):
            rows.append({"file": p.relative_to(BASE / "overleaf").as_posix(), "latex_label": label, "status": status,
                         "source": src, "md5": md5(p)})
    print("copies of unchanged 30 Sep figures (verified byte for byte)")
    for name, label, note in UNCHANGED:
        dst = OLD / name
        h = copy_verified(SEPT / name, dst)
        rows.append({"file": dst.relative_to(BASE / "overleaf").as_posix(), "latex_label": label,
                     "status": "unchanged since 30 Sep", "source": f"sept_images/figures/{name}" + (f"; {note}" if note else ""),
                     "md5": h})
        print("  copied", name)
    print("reviewed, not used (outside the upload folder)")
    for src, new_name, why in NOT_USED:
        h = copy_verified(src, NOTUSED / new_name)
        rows.append({"file": f"../_reviewed_not_used/{new_name}", "latex_label": "none", "status": "do not use",
                     "source": f"{src.relative_to(ROOT).as_posix()}; {why}", "md5": h})
        print("  copied", new_name)
    with open(BASE / "FIGURE_MANIFEST.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} files listed in FIGURE_MANIFEST.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

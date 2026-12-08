#!/usr/bin/env python3
"""Generate publication-quality 2x3 figure for Reviewer 1 Comment 1.4:
Direct OCT4 cross-cluster bridging & three-site cleavage generality
(Full vs. Split-2(518) vs. Split-2(807) vs. Split-2(1171)).

Strictly follows figure_scripts/publication_style.py palette and typography.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
R1_4_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_4_DIR / "tables"
FIG_DIR = R1_4_DIR / "figures"

sys.path.insert(0, str(REPO_ROOT / "figure_scripts"))
from publication_style import (
    AXIS_LABEL_SIZE,
    COLORS,
    FONT,
    LAYERS,
    LEGEND_SIZE,
    OCT4_REGIONS,
    PANEL_LABEL_SIZE,
    TICK_LABEL_SIZE,
)

FULL_COL = COLORS["mixed"]       # #007C83 (intact 1-1581)
S518_COL = OCT4_REGIONS[1]       # #367FA5 (cut 518: M1-M4 / intact 1,063-aa C-IDR)
S807_COL = "#9B6D00"             # ochre   (exact Fig 3 palette; cut 807: 1-807 / 774-aa C-half)
S1171_COL = COLORS["MED1"]       # #C05A24 (exact MED1 rust; cut 1171: 1-1171 / 410-aa C-tail)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.labelsize": AXIS_LABEL_SIZE - 0.7,
        "axes.titlesize": 9.2,
        "xtick.labelsize": TICK_LABEL_SIZE - 0.4,
        "ytick.labelsize": TICK_LABEL_SIZE - 0.4,
        "legend.fontsize": LEGEND_SIZE - 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def rep_offsets(n: int, spread: float = 0.04) -> np.ndarray:
    return np.linspace(-spread, spread, n) if n > 1 else np.zeros(1)


def plot_band(ax, x, y, sd, color, label=None, ls="-", lw=1.85, alpha_fill=0.13):
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    sdm = np.where(np.isfinite(sd[mask]), sd[mask], 0.0)
    ax.plot(xm, ym, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(xm, ym - sdm, ym + sdm, color=color, alpha=alpha_fill, lw=0)


def main() -> int:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    br_grp = pd.read_csv(TABLES_DIR / "r1_4_bridging_group.csv").set_index(["system", "mode"])
    br_rep = pd.read_csv(TABLES_DIR / "r1_4_bridging_by_replicate.csv")
    lr_grp = pd.read_csv(TABLES_DIR / "r1_4_c1171_layers_reach_group.csv").set_index("system")
    lr_rep = pd.read_csv(TABLES_DIR / "r1_4_c1171_layers_reach_by_replicate.csv")
    lr_con = pd.read_csv(TABLES_DIR / "r1_4_c1171_layers_reach_contrasts.csv")
    rad = pd.read_csv(TABLES_DIR / "r1_4_c1171_f_linked_radial_group.csv")

    fig, axes = plt.subplots(2, 3, figsize=(12.1, 7.0))

    # =========================================================================
    # (A) Per-chain distribution of distinct OCT4 components contacted (+DNA)
    # =========================================================================
    ax = axes[0, 0]
    bins = ["0", "1", "2", "3", r"$\geq 4$"]
    cols = ["frac_m_eq_0", "frac_m_eq_1", "frac_m_eq_2", "frac_m_eq_3", "frac_m_ge_4"]
    x = np.arange(len(bins), dtype=float)
    w = 0.195
    for off, (sys_name, mode, lbl, col) in (
        (-1.5 * w, ("M10O90D1", "physical", "Full (1–1581)", FULL_COL)),
        (-0.5 * w, ("M10O90D1-S2_c518", "physical", "Split-2(518)", S518_COL)),
        (+0.5 * w, ("M10O90D1-S2", "physical", "Split-2(807)", S807_COL)),
        (+1.5 * w, ("M10O90D1-S2_c1171", "physical", "Split-2(1171)", S1171_COL)),
    ):
        m = [float(br_grp.loc[(sys_name, mode), f"{c}_mean"]) for c in cols]
        s = [float(br_grp.loc[(sys_name, mode), f"{c}_sd"]) for c in cols]
        ax.bar(x + off, m, width=w, yerr=s, capsize=1.7, color=col, edgecolor="#222222", lw=0.6, label=lbl)
    ax.axvline(1.5, color="#555555", linestyle=":", linewidth=1.0)
    ax.text(2.95, 0.37, r"Bridging ($\geq 2$ clusters)", ha="center", fontsize=7.4, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylim(0.0, 0.72)
    ax.set_xlabel("Distinct OCT4-only components per MED1")
    ax.set_ylabel("Fraction of MED1 chains / fragments")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # =========================================================================
    # (B) Fraction of MED1 chains bridging >=2 components (size>=1 & size>=2)
    # =========================================================================
    ax = axes[0, 1]
    conds_b = [
        ("M10O90D1", "physical", "+DNA\nFull", FULL_COL),
        ("M10O90D1-S2_c518", "physical", "+DNA\nc518", S518_COL),
        ("M10O90D1-S2", "physical", "+DNA\nc807", S807_COL),
        ("M10O90D1-S2_c1171", "physical", "+DNA\nc1171", S1171_COL),
        ("M10O90", "physical", "−DNA\nFull", FULL_COL),
        ("M10O90-S2", "physical", "−DNA\nc807", S807_COL),
    ]
    xb = np.array([0.0, 1.0, 2.0, 3.0, 4.3, 5.3])
    wb = 0.36
    for gi, (sn, md, _, col) in enumerate(conds_b):
        for dx, mcol, hatch in ((-wb / 2 - 0.015, "frac_med1_bridging_ge2_comp_all", None),
                                (+wb / 2 + 0.015, "frac_med1_bridging_ge2_comp_ge2", "///")):
            vals = br_rep[(br_rep["system"] == sn) & (br_rep["mode"] == md)][mcol].to_numpy(float)
            mv, sv = float(np.mean(vals)), float(np.std(vals, ddof=1))
            kw = dict(width=wb, color=col if hatch is None else "white",
                      edgecolor="#222222" if hatch is None else col, lw=0.72 if hatch is None else 1.1, zorder=2)
            if hatch:
                kw["hatch"] = hatch
            ax.bar(xb[gi] + dx, mv, **kw)
            ax.errorbar(xb[gi] + dx, mv, yerr=sv, fmt="none", ecolor="black", elinewidth=0.8, capsize=1.8, zorder=4)
            ax.scatter(xb[gi] + dx + rep_offsets(len(vals), 0.035), vals,
                       s=10, facecolor="white", edgecolor="#222222", lw=0.55, zorder=5)
    ax.axvline(3.65, color="#CCCCCC", linestyle=":", linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([c[2] for c in conds_b], fontsize=7.2)
    ax.set_ylim(0.0, 0.84)
    ax.set_ylabel("Fraction of MED1 bridging ≥2 clusters")
    b_handles = [
        Patch(facecolor="#666666", edgecolor="#222222", lw=0.7, label=r"All OCT4 comp. (size $\geq 1$)"),
        Patch(facecolor="white", edgecolor="#444444", lw=1.0, hatch="///", label=r"Multi-chain clusters (size $\geq 2$)"),
    ]
    ax.legend(handles=b_handles, frameon=False, loc="upper left", handlelength=1.2)
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # =========================================================================
    # (C) Whole-system cross-cluster vs same-cluster OCT4 pairs per frame
    # =========================================================================
    ax = axes[0, 2]
    conds_c = [
        ("M10O90D1", "physical", "Full"),
        ("M10O90D1-S2_c518", "physical", "c518"),
        ("M10O90D1-S2", "physical", "c807"),
        ("M10O90D1-S2_c1171", "physical", "c1171"),
        ("M10O90D1-S2_c518", "parent_collapsed", "c518\npar"),
        ("M10O90D1-S2", "parent_collapsed", "c807\npar"),
        ("M10O90D1-S2_c1171", "parent_collapsed", "c1171\npar"),
    ]
    xc = np.array([0.0, 1.0, 2.0, 3.0, 4.25, 5.25, 6.25])
    wc = 0.36
    for gi, (sn, md, _) in enumerate(conds_c):
        for dx, mcol, col_hex in (
            (-wc / 2 - 0.015, "system_cross_cluster_oct4_pairs", FULL_COL),
            (+wc / 2 + 0.015, "system_same_cluster_oct4_pairs", "#C4C9D0"),
        ):
            vals = br_rep[(br_rep["system"] == sn) & (br_rep["mode"] == md)][mcol].to_numpy(float)
            mv, sv = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ax.bar(xc[gi] + dx, mv, width=wc, color=col_hex, edgecolor="#222222", lw=0.68, zorder=2)
            ax.errorbar(xc[gi] + dx, mv, yerr=sv, fmt="none", ecolor="black", elinewidth=0.8, capsize=1.7, zorder=4)
            ax.scatter(xc[gi] + dx + rep_offsets(len(vals), 0.035), vals,
                       s=10, facecolor="white", edgecolor="#222222", lw=0.55, zorder=5)
    ax.axvline(3.62, color="#CCCCCC", linestyle=":", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[2] for c in conds_c], fontsize=7.0)
    ax.set_ylim(0, 146)
    ax.set_ylabel("Co-contacted OCT4 pairs / frame (+DNA)")
    c_handles = [
        Patch(facecolor=FULL_COL, edgecolor="#222222", lw=0.7, label="Cross-cluster (bridged)"),
        Patch(facecolor="#C4C9D0", edgecolor="#222222", lw=0.7, label="Same-cluster (intra-cluster)"),
    ]
    ax.legend(handles=c_handles, frameon=False, loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.65)
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # =========================================================================
    # (D) DNA-neighborhood layers: Full vs c518 vs c807 vs c1171
    # =========================================================================
    ax = axes[1, 0]
    syss_d = [
        ("M10O90D1", "Full\n(1–1581)"),
        ("M10O90D1-S2_c518", "Split-2\n(cut 518)"),
        ("M10O90D1-S2", "Split-2\n(cut 807)"),
        ("M10O90D1-S2_c1171", "Split-2\n(cut 1171)"),
    ]
    xd = np.arange(len(syss_d), dtype=float)
    wd = 0.50
    for si, (sn, _) in enumerate(syss_d):
        d_m = float(lr_grp.loc[sn, "direct_all_frac_mean"])
        s_m = float(lr_grp.loc[sn, "second_all_frac_mean"])
        t_m = float(lr_grp.loc[sn, "third_plus_all_frac_mean"])
        l_vals = lr_rep[lr_rep["system"] == sn]["linked_all_frac"].to_numpy(float)
        ax.bar(xd[si], d_m, width=wd, color=LAYERS[0], edgecolor="#222222", lw=0.72, zorder=2)
        ax.bar(xd[si], s_m, bottom=d_m, width=wd, color=LAYERS[1], edgecolor="#222222", lw=0.72, zorder=2)
        ax.bar(xd[si], t_m, bottom=d_m + s_m, width=wd, color=LAYERS[2], edgecolor="#222222", lw=0.72, zorder=2)
        ax.errorbar(xd[si], float(np.mean(l_vals)), yerr=float(np.std(l_vals, ddof=1)),
                    fmt="none", ecolor="black", elinewidth=0.85, capsize=2.2, zorder=4)
        ax.scatter(xd[si] + rep_offsets(len(l_vals), 0.065), l_vals,
                   s=13, facecolor="white", edgecolor="#222222", lw=0.6, zorder=5)
        ind_o = float(lr_grp.loc[sn, "indirect_OCT4_n_mean"])
        ax.text(xd[si], float(np.mean(l_vals)) + float(np.std(l_vals, ddof=1)) + 0.02,
                f"O$_{{\\mathrm{{ind}}}}$: {ind_o:.1f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color="#222222")
    ax.set_xticks(xd)
    ax.set_xticklabels([s[1] for s in syss_d], fontsize=7.4)
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Protein chain fraction (+DNA)")
    d_handles = [
        Patch(facecolor=LAYERS[0], edgecolor="#222222", lw=0.7, label="Direct"),
        Patch(facecolor=LAYERS[1], edgecolor="#222222", lw=0.7, label="2nd-order"),
        Patch(facecolor=LAYERS[2], edgecolor="#222222", lw=0.7, label="≥3rd-order"),
    ]
    ax.legend(handles=d_handles, frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.6)
    ax.text(-0.14, 1.03, "D", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # =========================================================================
    # (E) Spatial reach d90_linked across Full, c518, c807, c1171
    # =========================================================================
    ax = axes[1, 1]
    sp_e = [
        ("ALL_linked_d90", "All\nprotein"),
        ("OCT4_linked_d90", "OCT4"),
        ("MED1_linked_d90", "MED1"),
    ]
    xe = np.arange(len(sp_e), dtype=float) * 1.38
    we = 0.245
    sys_e = [
        ("M10O90D1", -1.5 * we - 0.015, FULL_COL, "Full (1–1581)"),
        ("M10O90D1-S2_c518", -0.5 * we - 0.005, S518_COL, "S2(518): 1063-aa C"),
        ("M10O90D1-S2", +0.5 * we + 0.005, S807_COL, "S2(807): 774-aa C"),
        ("M10O90D1-S2_c1171", +1.5 * we + 0.015, S1171_COL, "S2(1171): 410-aa C"),
    ]
    for si, (col, _) in enumerate(sp_e):
        for sn, dx, col_hex, _ in sys_e:
            vals = lr_rep[lr_rep["system"] == sn][col].to_numpy(float)
            mv, sv = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ax.bar(xe[si] + dx, mv, width=we, color=col_hex, edgecolor="#222222", lw=0.7, zorder=2)
            ax.errorbar(xe[si] + dx, mv, yerr=sv, fmt="none", ecolor="black", elinewidth=0.85, capsize=1.8, zorder=4)
            ax.scatter(xe[si] + dx + rep_offsets(len(vals), 0.032), vals,
                       s=11, facecolor="white", edgecolor="#222222", lw=0.55, zorder=5)
        for sn, dx in (
            ("M10O90D1-S2_c518", -0.5 * we - 0.005),
            ("M10O90D1-S2", +0.5 * we + 0.005),
            ("M10O90D1-S2_c1171", +1.5 * we + 0.015),
        ):
            row = lr_con[(lr_con["split_system"] == sn) & (lr_con["metric"] == col)].iloc[0]
            pct = float(row["pct_mean"])
            top = float(row["split_mean"] + row["split_sd"])
            ax.text(xe[si] + dx, top + 0.75, f"{pct:+.0f}%", ha="center", va="bottom",
                    fontsize=6.2, fontweight="bold", color="#222222")
    ax.set_xticks(xe)
    ax.set_xticklabels([s[1] for s in sp_e])
    ax.set_ylim(0, 44.5)
    ax.set_ylabel(r"DNA-linked spatial reach $d_{90}$ (nm)")
    e_handles = [
        Patch(facecolor=c, edgecolor="#222222", lw=0.65, label=lb)
        for _, _, c, lb in sys_e
    ]
    ax.legend(handles=e_handles, frameon=False, loc="upper left", ncol=2, fontsize=6.4,
              handlelength=1.0, columnspacing=0.6)
    ax.text(-0.14, 1.03, "E", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # =========================================================================
    # (F) Radial DNA-linked fraction f_linked(r): Full vs c518 vs c807 vs c1171
    # =========================================================================
    ax = axes[1, 2]
    r_lim = 38.0
    for sn, col, lbl in (
        ("M10O90D1", FULL_COL, "Full (1–1581)"),
        ("M10O90D1-S2_c518", S518_COL, "Split-2(518)"),
        ("M10O90D1-S2", S807_COL, "Split-2(807)"),
        ("M10O90D1-S2_c1171", S1171_COL, "Split-2(1171)"),
    ):
        sub_m = rad[(rad["system"] == sn) & (rad["species"] == "MED1") & (rad["r_nm"] <= r_lim)].sort_values("r_nm")
        sub_o = rad[(rad["system"] == sn) & (rad["species"] == "OCT4") & (rad["r_nm"] <= r_lim)].sort_values("r_nm")
        plot_band(ax, sub_m["r_nm"].to_numpy(), sub_m["f_linked_mean"].to_numpy(),
                  sub_m["f_linked_sd"].to_numpy(), col, label=lbl, ls="-", lw=1.9, alpha_fill=0.13)
        plot_band(ax, sub_o["r_nm"].to_numpy(), sub_o["f_linked_mean"].to_numpy(),
                  sub_o["f_linked_sd"].to_numpy(), col, label=None, ls="--", lw=1.3, alpha_fill=0.05)
    ax.plot([], [], color="#333333", ls="-", lw=1.8, label="Solid: MED1")
    ax.plot([], [], color="#333333", ls="--", lw=1.3, label="Dashed: OCT4")
    ax.set_xlim(0, r_lim)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Nearest-DNA distance $r$ (nm)")
    ax.set_ylabel(r"DNA-linked fraction $f_{\mathrm{linked}}(r)$")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9, handlelength=1.5)
    ax.text(-0.14, 1.03, "F", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    fig.tight_layout(w_pad=1.6, h_pad=1.6)
    fig.savefig(FIG_DIR / "fig_r1_4_oct4_cluster_bridging.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_r1_4_oct4_cluster_bridging.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_r1_4_oct4_cluster_bridging.pdf'} and .png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

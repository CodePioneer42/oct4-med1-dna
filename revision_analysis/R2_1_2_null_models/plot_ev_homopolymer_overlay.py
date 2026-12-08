#!/usr/bin/env python3
"""Minimalist Fig 1C/1D and Fig S3 style overlays of pure excluded-volume homopolymer MD (*_ev).

Strictly preserves the exact palette, typography, markers, axes, and physical quantities of
figure_scripts/publication_style.py, plot_reframed_figures.py (Fig 1C/D), and
plot_reframed_supplementary.py (Fig S3).

Outputs under revision_analysis/R2_1_2_null_models/figures/:
  1. fig_r2_1_2_ev_homopolymer_overlay.{pdf,png}:
     2x2 clean publication comparison of MOFF MD (solid, n=3 mean +/- SD + replicate circles)
     vs. zero-parameter purely repulsive excluded-volume homopolymer MD (*_ev, eps=0, q=0,
     dashed/open diamonds, 0.5-1.5 us mean +/- 0.25-us block SD):
       (A) Fig 1C analog: Direct-protein LCC fraction & Free-chain fraction (0-50% MED1)
       (B) Fig 1D analog: Total partners per MED1 (1,581-mer) and OCT4 (360-mer) chain
       (C) Fig S3A analog: Species-resolved partners per MED1 (long) chain (OCT4 & MED1)
       (D) Fig S3B analog: Species-resolved partners per OCT4 (short) chain (OCT4 & MED1)
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
R2_DIR = Path(__file__).resolve().parent
TABLES_DIR = R2_DIR / "tables"
FIG_DIR = R2_DIR / "figures"

sys.path.insert(0, str(REPO_ROOT / "figure_scripts"))
from publication_style import (
    AXIS_LABEL_SIZE,
    COLORS,
    FONT,
    LEGEND_SIZE,
    PANEL_LABEL_SIZE,
    TICK_LABEL_SIZE,
)

OCT4_COL = COLORS["OCT4"]   # #1B4965
MED1_COL = COLORS["MED1"]   # #C05A24
EV_GREY = "#5B6470"
COMP_SYSTEMS = ("M0O100", "M5O95", "M10O90", "M15O85", "M20O80", "M25O75", "M30O70", "M50O50")
PCT_MAP = {"M0O100": 0, "M5O95": 5, "M10O90": 10, "M15O85": 15, "M20O80": 20, "M25O75": 25, "M30O70": 30, "M50O50": 50}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
        "font.size": 8.8,
        "axes.labelsize": AXIS_LABEL_SIZE - 0.5,
        "axes.titlesize": 9.4,
        "xtick.labelsize": TICK_LABEL_SIZE - 0.2,
        "ytick.labelsize": TICK_LABEL_SIZE - 0.2,
        "legend.fontsize": LEGEND_SIZE - 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def rep_offsets(n: int, spread: float = 0.65) -> np.ndarray:
    return np.linspace(-spread, spread, n) if n > 1 else np.zeros(1)


def main() -> int:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    moff_grp = pd.read_csv(TABLES_DIR / "r2_1_2_null_models_group.csv").set_index("system")
    moff_rep = pd.read_csv(TABLES_DIR / "r2_1_2_null_models_by_replicate.csv")
    ev_prod = pd.read_csv(TABLES_DIR / "ev_homopolymer_production_summary.csv")
    ev12 = ev_prod[np.isclose(ev_prod["cutoff_nm"], 1.2)].sort_values("med1_pct")

    cg = pd.read_csv("/home/tjh/TJH/paper_analysis/outputs/tables/balanced_cluster_group.csv")
    cg12 = cg[np.isclose(cg["cutoff_nm"], 1.2)].set_index("system")
    cr = pd.read_csv("/home/tjh/TJH/paper_analysis/outputs/tables/balanced_cluster_repeat.csv")
    cr12 = cr[np.isclose(cr["cutoff_nm"], 1.2)]

    x_all = np.array([PCT_MAP[s] for s in COMP_SYSTEMS], dtype=float)
    x_med = np.array([PCT_MAP[s] for s in COMP_SYSTEMS[1:]], dtype=float)
    x_ev = ev12["med1_pct"].to_numpy(dtype=float)
    ev_med = ev12[ev12["med1_pct"] > 0]
    x_ev_med = ev_med["med1_pct"].to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))

    # =========================================================================
    # (A) Fig 1C style: Direct-protein LCC & Free-chain fraction (MOFF vs EV)
    # =========================================================================
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.7)

    # MOFF LCC (solid black filled circles + replicate circles, matching Fig 1C)
    lcc_m = np.array([moff_grp.loc[s, "LCC_MD_mean"] for s in COMP_SYSTEMS])
    lcc_sd = np.array([moff_grp.loc[s, "LCC_MD_sd"] for s in COMP_SYSTEMS])
    ax.plot(x_all, lcc_m, color="black", lw=1.35, zorder=2)
    ax.errorbar(x_all, lcc_m, yerr=lcc_sd, fmt="none", ecolor="black", elinewidth=0.8, capsize=2.4, zorder=3)
    ax.scatter(x_all, lcc_m, s=26, color="black", edgecolor="black", lw=0.6, zorder=4)
    for s, xi in zip(COMP_SYSTEMS, x_all):
        rv = moff_rep[moff_rep["system"] == s]["LCC_MD"].to_numpy(float)
        ax.scatter(xi + rep_offsets(len(rv), 0.7), rv, s=12, facecolor="white", edgecolor="black", lw=0.6, zorder=5)

    # EV LCC (dashed teal/charcoal diamonds — zero-parameter pure EV polymer MD)
    ax.plot(x_ev, ev12["LCC_mean"], color="#007C83", lw=1.6, ls="--", zorder=3)
    ax.errorbar(x_ev, ev12["LCC_mean"], yerr=ev12["LCC_block_sd"], fmt="D", color="#007C83",
                markerfacecolor="white", markeredgecolor="#007C83", markeredgewidth=1.2,
                markersize=5.4, elinewidth=0.9, capsize=2.6, zorder=6)

    # Steric rigid-body null LCC (dotted gray triangles — no attraction, collapsed MOFF coils)
    st_m = np.array([moff_grp.loc[s, "LCC_steric_geom_mean"] for s in COMP_SYSTEMS])
    ax.plot(x_all, st_m, color="#888888", lw=1.1, ls=":", zorder=2)

    # MOFF Free-chain fraction (right axis, matching Fig 1C squares)
    fr_m = np.array([cg12.loc[s, "monomer_fraction_mean"] for s in COMP_SYSTEMS])
    fr_sd = np.array([cg12.loc[s, "monomer_fraction_sd"] for s in COMP_SYSTEMS])
    ax2.plot(x_all, fr_m, color="#444444", lw=1.0, ls="-.", zorder=1)
    ax2.errorbar(x_all, fr_m, yerr=fr_sd, fmt="s", color="#444444", markerfacecolor="white",
                 markeredgecolor="#444444", markersize=4.0, elinewidth=0.7, capsize=2.0, zorder=3)
    # EV Free-chain fraction (right axis)
    ax2.plot(x_ev, ev12["free_frac_mean"], color="#007C83", lw=1.0, ls=":", alpha=0.8, zorder=1)
    ax2.scatter(x_ev, ev12["free_frac_mean"], s=20, marker="s", facecolor="white",
                edgecolor="#007C83", lw=1.0, zorder=4)

    ax.set_xlim(-3, 54)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xticklabels(["0\n(OCT4)", "10", "20", "30", "40", "50"])
    ax.set_ylim(0.0, 0.86)
    ax2.set_ylim(0.0, 0.62)
    ax.set_xlabel("Long-chain / MED1 molecule fraction (%)")
    ax.set_ylabel("LCC fraction (left)")
    ax2.set_ylabel("Free-chain fraction (right)", color="#444444")
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_a = [
        Line2D([0], [0], color="black", lw=1.35, marker="o", markersize=4.8, label="MOFF MD: LCC"),
        Line2D([0], [0], color="#007C83", lw=1.6, ls="--", marker="D", markerfacecolor="white", markersize=5.0, label=r"Pure-EV MD ($\varepsilon=0, q=0$): LCC"),
        Line2D([0], [0], color="#888888", lw=1.1, ls=":", label="Rigid-body steric null: LCC"),
        Line2D([0], [0], color="#444444", lw=1.0, ls="-.", marker="s", markerfacecolor="white", markersize=4.2, label="MOFF / EV: Free chain (right)"),
    ]
    ax.legend(handles=handles_a, frameon=False, loc="upper left", handlelength=1.8)

    # =========================================================================
    # (B) Fig 1D style: Total direct partners per MED1 vs OCT4 chain (MOFF vs EV)
    # =========================================================================
    ax = axes[0, 1]
    for metric, x_arr, syss, ev_col, ev_sd_col, x_e, col, lbl in [
        ("deg_MED1_MD", x_med, COMP_SYSTEMS[1:], "deg_MED1_mean", "deg_MED1_block_sd", x_ev_med, MED1_COL, "MED1 / 1,581-mer"),
        ("deg_OCT4_MD", x_all, COMP_SYSTEMS, "deg_OCT4_mean", "deg_OCT4_block_sd", x_ev, OCT4_COL, "OCT4 / 360-mer"),
    ]:
        ym = np.array([moff_grp.loc[s, f"{metric}_mean"] for s in syss])
        ysd = np.array([moff_grp.loc[s, f"{metric}_sd"] for s in syss])
        ax.plot(x_arr, ym, color=col, lw=1.35, zorder=2)
        ax.errorbar(x_arr, ym, yerr=ysd, fmt="none", ecolor=col, elinewidth=0.8, capsize=2.4, zorder=3)
        ax.scatter(x_arr, ym, s=26, color=col, edgecolor="black", lw=0.55, zorder=4)
        for s, xi in zip(syss, x_arr):
            rv = moff_rep[moff_rep["system"] == s][metric].dropna().to_numpy(float)
            ax.scatter(xi + rep_offsets(len(rv), 0.7), rv, s=12, facecolor="white", edgecolor=col, lw=0.6, zorder=5)

        ev_sub = ev_med if "MED1" in metric else ev12
        ax.plot(x_e, ev_sub[ev_col], color=col, lw=1.55, ls="--", zorder=3)
        ax.errorbar(x_e, ev_sub[ev_col], yerr=ev_sub[ev_sd_col], fmt="D", color=col,
                    markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.2,
                    markersize=5.2, elinewidth=0.9, capsize=2.5, zorder=6)

    ax.set_xlim(-3, 54)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xticklabels(["0\n(OCT4)", "10", "20", "30", "40", "50"])
    ax.set_ylim(0.5, 3.65)
    ax.set_xlabel("Long-chain / MED1 molecule fraction (%)")
    ax.set_ylabel("Total direct partners per chain")
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_b = [
        Line2D([0], [0], color=MED1_COL, lw=1.35, marker="o", markeredgecolor="black", markersize=5.0, label="MOFF: MED1 (1,581 aa)"),
        Line2D([0], [0], color=MED1_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=5.0, label="Pure-EV: 1,581-mer"),
        Line2D([0], [0], color=OCT4_COL, lw=1.35, marker="o", markeredgecolor="black", markersize=5.0, label="MOFF: OCT4 (360 aa)"),
        Line2D([0], [0], color=OCT4_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=5.0, label="Pure-EV: 360-mer"),
    ]
    ax.legend(handles=handles_b, frameon=False, loc="center", bbox_to_anchor=(0.48, 0.41), ncol=2, columnspacing=1.0, handlelength=1.6)

    # =========================================================================
    # (C) Fig S3A style: Species-resolved partners per MED1 (1,581-mer) chain
    # =========================================================================
    ax = axes[1, 0]
    for moff_col, ev_col, ev_sd_col, col, mk, lbl in [
        ("k_M_to_O_MD", "k_M_to_O_mean", "k_M_to_O_block_sd", OCT4_COL, "o", "OCT4 / 360-mer partners"),
        ("k_M_to_M_MD", "k_M_to_M_mean", "k_M_to_M_block_sd", MED1_COL, "s", "MED1 / 1,581-mer partners"),
    ]:
        ym = np.array([moff_grp.loc[s, f"{moff_col}_mean"] for s in COMP_SYSTEMS[1:]])
        ysd = np.array([moff_grp.loc[s, f"{moff_col}_sd"] for s in COMP_SYSTEMS[1:]])
        ax.plot(x_med, ym, color=col, lw=1.35, zorder=2)
        ax.errorbar(x_med, ym, yerr=ysd, fmt="none", ecolor=col, elinewidth=0.8, capsize=2.4, zorder=3)
        ax.scatter(x_med, ym, s=26, marker=mk, color=col, edgecolor="white", lw=0.55, zorder=4)
        for s, xi in zip(COMP_SYSTEMS[1:], x_med):
            rv = moff_rep[moff_rep["system"] == s][moff_col].dropna().to_numpy(float)
            ax.scatter(xi + rep_offsets(len(rv), 0.7), rv, s=12, marker=mk, facecolor="white", edgecolor=col, lw=0.6, zorder=5)

        ax.plot(x_ev_med, ev_med[ev_col], color=col, lw=1.55, ls="--", zorder=3)
        ax.errorbar(x_ev_med, ev_med[ev_col], yerr=ev_med[ev_sd_col], fmt="D", color=col,
                    markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.2,
                    markersize=5.2, elinewidth=0.9, capsize=2.5, zorder=6)

    ax.set_xlim(0, 54)
    ax.set_xticks([5, 10, 20, 30, 40, 50])
    ax.set_ylim(0.0, 3.45)
    ax.set_xlabel("Long-chain / MED1 molecule fraction (%)")
    ax.set_ylabel("Partners per MED1 / 1,581-mer chain")
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_c = [
        Line2D([0], [0], color=OCT4_COL, lw=1.35, marker="o", markersize=5.0, label="MOFF: MED1→OCT4"),
        Line2D([0], [0], color=OCT4_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=4.8, label="Pure-EV: 1,581→360"),
        Line2D([0], [0], color=MED1_COL, lw=1.35, marker="s", markersize=4.8, label="MOFF: MED1→MED1"),
        Line2D([0], [0], color=MED1_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=4.8, label="Pure-EV: 1,581→1,581"),
    ]
    ax.legend(handles=handles_c, frameon=False, loc="upper right", handlelength=1.8)

    # =========================================================================
    # (D) Fig S3B style: Species-resolved partners per OCT4 (360-mer) chain
    # =========================================================================
    ax = axes[1, 1]
    for moff_col, ev_col, ev_sd_col, col, mk in [
        ("k_O_to_O_MD", "k_O_to_O_mean", "k_O_to_O_block_sd", OCT4_COL, "o"),
        ("k_O_to_M_MD", "k_O_to_M_mean", "k_O_to_M_block_sd", MED1_COL, "s"),
    ]:
        ym = np.array([moff_grp.loc[s, f"{moff_col}_mean"] for s in COMP_SYSTEMS])
        ysd = np.array([moff_grp.loc[s, f"{moff_col}_sd"] for s in COMP_SYSTEMS])
        ax.plot(x_all, ym, color=col, lw=1.35, zorder=2)
        ax.errorbar(x_all, ym, yerr=ysd, fmt="none", ecolor=col, elinewidth=0.8, capsize=2.4, zorder=3)
        ax.scatter(x_all, ym, s=26, marker=mk, color=col, edgecolor="white", lw=0.55, zorder=4)
        for s, xi in zip(COMP_SYSTEMS, x_all):
            rv = moff_rep[moff_rep["system"] == s][moff_col].dropna().to_numpy(float)
            ax.scatter(xi + rep_offsets(len(rv), 0.7), rv, s=12, marker=mk, facecolor="white", edgecolor=col, lw=0.6, zorder=5)

        ax.plot(x_ev, ev12[ev_col], color=col, lw=1.55, ls="--", zorder=3)
        ax.errorbar(x_ev, ev12[ev_col], yerr=ev12[ev_sd_col], fmt="D", color=col,
                    markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.2,
                    markersize=5.2, elinewidth=0.9, capsize=2.5, zorder=6)

    ax.set_xlim(-3, 54)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xticklabels(["0\n(OCT4)", "10", "20", "30", "40", "50"])
    ax.set_ylim(0.0, 1.48)
    ax.set_xlabel("Long-chain / MED1 molecule fraction (%)")
    ax.set_ylabel("Partners per OCT4 / 360-mer chain")
    ax.text(-0.14, 1.03, "D", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_d = [
        Line2D([0], [0], color=OCT4_COL, lw=1.35, marker="o", markersize=5.0, label="MOFF: OCT4→OCT4"),
        Line2D([0], [0], color=OCT4_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=4.8, label="Pure-EV: 360→360"),
        Line2D([0], [0], color=MED1_COL, lw=1.35, marker="s", markersize=4.8, label="MOFF: OCT4→MED1"),
        Line2D([0], [0], color=MED1_COL, lw=1.55, ls="--", marker="D", markerfacecolor="white", markersize=4.8, label="Pure-EV: 360→1,581"),
    ]
    ax.legend(handles=handles_d, frameon=False, loc="upper right", handlelength=1.8)

    fig.tight_layout(w_pad=1.9, h_pad=1.6)
    fig.savefig(FIG_DIR / "fig_r2_1_2_ev_homopolymer_overlay.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_r2_1_2_ev_homopolymer_overlay.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_r2_1_2_ev_homopolymer_overlay.pdf'} and .png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

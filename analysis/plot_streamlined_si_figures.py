#!/usr/bin/env python3
"""Generate the streamlined, zero-subtitle new Supporting Information figures
(S10, S11, S12, S13) strictly unified to the 261012_JCIM_checked / Fig 1-4
palette, typography, and observables.

Figures produced under outputs/supplementary/:
  - figS10_ev_homopolymer_null.pdf   (2 panels: LCC/Free & Partners/chain vs EV null)
  - figS11_convergence_exchange_cutoff.pdf (3 panels: 0-5 us d90, transitions, cutoff)
  - figS12_species_radial_and_cterm_bridging.pdf (4 panels: OCT4/MED1 g+f, F1/F2 DNA, bridging)
  - figS13_salt_150mM_robustness.pdf (3 panels: 150 mM g_all, f_linked, d90)
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV_ANALYSIS = HERE.parent / "revision_analysis"
OUT_DIR = HERE / "outputs" / "supplementary"
sys.path.insert(0, str(HERE))

from publication_style import (
    AXIS_LABEL_SIZE,
    COLORS,
    FONT,
    LEGEND_SIZE,
    MED1_REGIONS,
    OCT4_REGIONS,
    PANEL_LABEL_SIZE,
    TICK_LABEL_SIZE,
)

REPS = ("work", "work-1", "work-2")
COL_OCT4 = COLORS["OCT4"]        # #1B4965
COL_MED1 = COLORS["MED1"]        # #C05A24
COL_MED1_LT = MED1_REGIONS[3]    # #E29450
COL_FULL = COLORS["mixed"]       # #007C83
COL_S518 = OCT4_REGIONS[1]       # #367FA5
COL_S807 = "#9B6D00"             # ochre (exact Fig 3/4)
COL_S1171 = COLORS["MED1"]       # #C05A24
COL_SLATE = "#4A5568"
COL_GREY = "#6E6E6E"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.17, y: float = 1.03) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        clip_on=False,
        zorder=10,
    )


def rep_offsets(n: int, spread: float = 0.045) -> np.ndarray:
    return np.linspace(-spread, spread, n) if n > 1 else np.zeros(1)


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# S10: Pure excluded-volume homopolymer control (-DNA, matching Fig 1C/D + Rg)
# =============================================================================
def _draw_x_break(ax: plt.Axes, x: float = 56.0) -> None:
    transform = ax.get_xaxis_transform()
    ax.plot(
        [x - 1.5, x + 1.5], [0, 0],
        transform=transform, color="white", lw=3.0, solid_capstyle="butt",
        clip_on=False, zorder=9,
    )
    for off in (-0.65, 0.65):
        ax.plot(
            [x + off - 0.30, x + off + 0.30], [-0.022, 0.022],
            transform=transform, color="black", lw=0.95, clip_on=False, zorder=10,
        )


def _set_fig1_comp_axis(ax: plt.Axes) -> None:
    ax.set(
        xlabel="MED1 molecule fraction (%)",
        xlim=(-4.0, 66.5),
        xticks=[0, 10, 20, 30, 40, 50, 62],
        xticklabels=["OCT4-\nonly", "10", "20", "30", "40", "50", "MED1-\nonly"],
    )
    ax.tick_params(axis="x", labelsize=7.4)
    _draw_x_break(ax, 56.0)


def plot_s10_ev_homopolymer() -> None:
    from scipy.stats import gaussian_kde

    ev = pd.read_csv(REV_ANALYSIS / "R2_1_2_null_models/tables/ev_homopolymer_vs_moff_comparison.csv")
    moff_grp = pd.read_csv(REV_ANALYSIS / "R2_1_2_null_models/tables/r2_1_2_null_models_group.csv").set_index("system")
    cg = pd.read_csv(str(Path(__file__).resolve().parent / "outputs" / "tables" / "balanced_cluster_group.csv"))
    cg12 = cg[np.isclose(cg["cutoff_nm"], 1.2)].set_index("system")
    pure_med1 = pd.read_csv(REV_ANALYSIS / "R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv")
    m142 = pure_med1[pure_med1["system"] == "M50O0_142mM"]

    comp_sys = ["M0O100", "M5O95", "M10O90", "M15O85", "M20O80", "M25O75", "M30O70", "M50O50"]
    x_comp = np.array([0, 5, 10, 15, 20, 25, 30, 50], dtype=float)
    x_full = np.append(x_comp, 62.0)

    lcc_moff = np.append([moff_grp.loc[s, "LCC_MD_mean"] for s in comp_sys], m142["direct_lcc_frac"].mean())
    lcc_moff_sd = np.append([moff_grp.loc[s, "LCC_MD_sd"] for s in comp_sys], m142["direct_lcc_frac"].std(ddof=1))
    free_moff = np.append([cg12.loc[s, "monomer_fraction_mean"] for s in comp_sys], m142["free_chain_frac"].mean())
    free_moff_sd = np.append([cg12.loc[s, "monomer_fraction_sd"] for s in comp_sys], m142["free_chain_frac"].std(ddof=1))

    x_med_full = np.append(x_comp[1:], 62.0)
    degM_moff = np.append([moff_grp.loc[s, "deg_MED1_MD_mean"] for s in comp_sys[1:]], m142["deg_MED1"].mean())
    degM_moff_sd = np.append([moff_grp.loc[s, "deg_MED1_MD_sd"] for s in comp_sys[1:]], m142["deg_MED1"].std(ddof=1))
    degO_moff = np.array([moff_grp.loc[s, "deg_OCT4_MD_mean"] for s in comp_sys])
    degO_moff_sd = np.array([moff_grp.loc[s, "deg_OCT4_MD_sd"] for s in comp_sys])

    rg_data = np.load(HERE / "outputs" / "rg_distributions_moff_vs_ev.npz")

    fig = plt.figure(figsize=(7.2, 5.45), constrained_layout=False)
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.08, 0.95],
        left=0.085, right=0.985, bottom=0.085, top=0.96, hspace=0.36,
    )
    top = gs[0, 0].subgridspec(1, 2, wspace=0.40)
    ax1 = fig.add_subplot(top[0, 0])
    ax2 = fig.add_subplot(top[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])

    # Panel A: LCC (left) and Free-chain (right), exact Fig 1C x-axis
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_linewidth(0.65)

    pct = ev["pct"].to_numpy(float)
    ax1.errorbar(
        x_full, lcc_moff, yerr=lcc_moff_sd,
        color="black", lw=1.25, ls="-", marker="o", ms=4.3,
        mfc="white", mec="black", mew=0.85, capsize=2.0, elinewidth=0.75, zorder=4,
    )
    ax1.errorbar(
        pct, ev["LCC_EV"], yerr=ev["LCC_EV_bsd"],
        color="black", lw=1.25, ls="--", marker="D", ms=4.3,
        mfc="white", mec="black", mew=0.9, capsize=2.2, elinewidth=0.8, zorder=5,
    )
    ax1_r.errorbar(
        x_full, free_moff, yerr=free_moff_sd,
        color=COL_SLATE, lw=1.15, ls="-", marker="s", ms=4.1,
        mfc="white", mec=COL_SLATE, mew=0.85, capsize=2.0, elinewidth=0.75, zorder=3,
    )
    ax1_r.errorbar(
        pct, ev["free_EV"], yerr=ev["free_EV_bsd"],
        color=COL_SLATE, lw=1.15, ls="--", marker="^", ms=4.5,
        mfc="white", mec=COL_SLATE, mew=0.9, capsize=2.2, elinewidth=0.8, zorder=3,
    )
    ax1.set(ylabel="LCC fraction", ylim=(0.0, 0.72), yticks=[0.0, 0.2, 0.4, 0.6])
    ax1_r.set(ylabel="Free-chain fraction", ylim=(0.0, 0.54), yticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax1_r.yaxis.label.set_color(COL_SLATE)
    ax1_r.tick_params(axis="y", colors=COL_SLATE)
    _set_fig1_comp_axis(ax1)
    ax1.legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.25, ls="-", marker="o", ms=4.2, mfc="white", mec="black", label="LCC (MOFF)"),
            Line2D([0], [0], color="black", lw=1.25, ls="--", marker="D", ms=4.1, mfc="white", mec="black", label="LCC (EV null)"),
            Line2D([0], [0], color=COL_SLATE, lw=1.15, ls="-", marker="s", ms=4.0, mfc="white", mec=COL_SLATE, label="Free (MOFF)"),
            Line2D([0], [0], color=COL_SLATE, lw=1.15, ls="--", marker="^", ms=4.3, mfc="white", mec=COL_SLATE, label="Free (EV null)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        ncols=2,
        columnspacing=0.65,
        handlelength=1.45,
        handletextpad=0.3,
        labelspacing=0.22,
        frameon=False,
        fontsize=6.6,
    )
    panel_letter(ax1, "A", x=-0.18, y=1.04)

    # Panel B: Partners per chain (exact Fig 1D x-axis)
    sub_m = ev[ev["pct"] > 0]
    ax2.errorbar(
        x_med_full, degM_moff, yerr=degM_moff_sd,
        color=COL_MED1, lw=1.25, ls="-", marker="o", ms=4.3,
        mfc="white", mec=COL_MED1, mew=0.85, capsize=2.0, elinewidth=0.75, zorder=4,
    )
    ax2.errorbar(
        sub_m["pct"], sub_m["degM_EV"], yerr=sub_m["degM_EV_bsd"],
        color=COL_MED1, lw=1.25, ls="--", marker="D", ms=4.3,
        mfc="white", mec=COL_MED1, mew=0.9, capsize=2.2, elinewidth=0.8, zorder=5,
    )
    ax2.errorbar(
        x_comp, degO_moff, yerr=degO_moff_sd,
        color=COL_OCT4, lw=1.25, ls="-", marker="o", ms=4.3,
        mfc="white", mec=COL_OCT4, mew=0.85, capsize=2.0, elinewidth=0.75, zorder=4,
    )
    ax2.errorbar(
        pct, ev["degO_EV"], yerr=ev["degO_EV_bsd"],
        color=COL_OCT4, lw=1.25, ls="--", marker="D", ms=4.3,
        mfc="white", mec=COL_OCT4, mew=0.9, capsize=2.2, elinewidth=0.8, zorder=5,
    )
    ax2.set(ylabel="Partners per chain", ylim=(0.45, 3.85), yticks=[1, 2, 3])
    _set_fig1_comp_axis(ax2)
    ax2.legend(
        handles=[
            Line2D([0], [0], color=COL_MED1, lw=1.25, ls="-", marker="o", ms=4.2, mfc="white", mec=COL_MED1, label="MED1 (MOFF)"),
            Line2D([0], [0], color=COL_MED1, lw=1.25, ls="--", marker="D", ms=4.1, mfc="white", mec=COL_MED1, label="1,581-mer (EV null)"),
            Line2D([0], [0], color=COL_OCT4, lw=1.25, ls="-", marker="o", ms=4.2, mfc="white", mec=COL_OCT4, label="OCT4 (MOFF)"),
            Line2D([0], [0], color=COL_OCT4, lw=1.25, ls="--", marker="D", ms=4.1, mfc="white", mec=COL_OCT4, label="360-mer (EV null)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncols=2,
        columnspacing=0.65,
        handlelength=1.45,
        handletextpad=0.3,
        labelspacing=0.22,
        frameon=False,
        fontsize=6.5,
    )
    panel_letter(ax2, "B", x=-0.16, y=1.04)

    # Panel C: Per-chain Rg probability density distributions (MOFF vs EV null, 25% MED1)
    r_grid = np.linspace(0.5, 31.0, 500)
    curves = [
        ("M25O75__OCT4", "OCT4 (MOFF)", COL_OCT4, "-", True),
        ("M25O75_ev__OCT4", "360-mer (EV null)", COL_OCT4, "--", False),
        ("M25O75__MED1", "MED1 (MOFF)", COL_MED1, "-", True),
        ("M25O75_ev__MED1", "1,581-mer (EV null)", COL_MED1, "--", False),
    ]
    for key, label, color, ls, filled in curves:
        vals = rg_data[key].astype(float)
        kde = gaussian_kde(vals, bw_method="scott")
        pdf = kde(r_grid)
        mean_v = float(vals.mean())
        ax3.plot(r_grid, pdf, color=color, ls=ls, lw=1.55, label=f"{label} ({mean_v:.1f} nm)", zorder=4 if filled else 5)
        if filled:
            ax3.fill_between(r_grid, 0.0, pdf, color=color, alpha=0.18, lw=0, zorder=2)
        else:
            ax3.fill_between(r_grid, 0.0, pdf, color=color, alpha=0.06, lw=0, zorder=1)
        ax3.vlines(
            mean_v,
            0.0,
            float(kde(mean_v)[0]),
            color=color,
            ls=":" if not filled else "-",
            lw=0.85,
            alpha=0.70,
            zorder=3,
        )

    ax3.set(
        xlabel=r"Single-chain radius of gyration $R_g$ (nm)",
        ylabel=r"Probability density ($\mathrm{nm}^{-1}$)",
        xlim=(0.0, 31.0),
        ylim=(0.0, 0.72),
        xticks=[0, 5, 10, 15, 20, 25, 30],
        yticks=[0.0, 0.2, 0.4, 0.6],
    )
    ax3.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        ncols=2,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.4,
        labelspacing=0.30,
        frameon=False,
        fontsize=7.3,
    )
    panel_letter(ax3, "C", x=-0.085, y=1.04)
    save_fig(fig, "figS10_ev_homopolymer_null")


# =============================================================================
# S11: Equilibration (0-5 us d90), Dynamic Exchange, and Cutoff Sensitivity
# =============================================================================
def plot_s11_convergence_exchange_cutoff() -> None:
    traces = pd.read_csv(REV_ANALYSIS / "R1_3_convergence/tables/r1_3_traces_100ns_group.csv")
    exch_rep = pd.read_csv(REV_ANALYSIS / "R1_3_convergence/tables/r1_3_exchange_by_replicate.csv")
    cut_rep = pd.read_csv(REV_ANALYSIS / "R1_3_convergence/tables/r1_3_cutoff_sensitivity_by_replicate.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)

    # Panel A: 0-5 us time trace of DNA-linked d90
    ax_a.axvspan(0.0, 1.0, color="#EAEAEA", zorder=0)
    ax_a.axvline(1.0, color="#888888", ls=":", lw=0.8, zorder=1)
    for sys_name, label, color in [
        ("M0O100D1", "OCT4-only", COL_OCT4),
        ("M10O90D1", "Full", COL_FULL),
        ("M10O90D1-S2", "S2(807)", COL_S807),
    ]:
        sub = traces[traces["system"] == sys_name].sort_values("window_100ns")
        t = sub["window_100ns"].to_numpy(float)
        m = sub["ALL_linked_d90_nm_mean"].to_numpy(float)
        s = sub["ALL_linked_d90_nm_sd"].to_numpy(float)
        ax_a.plot(t, m, color=color, lw=1.35, label=label, zorder=3)
        ax_a.fill_between(t, m - s, m + s, color=color, alpha=0.14, lw=0, zorder=2)
    ax_a.set(
        xlabel=r"Time ($\mu$s)",
        ylabel=r"DNA-linked $d_{90}$ (nm)",
        xlim=(0.0, 5.0),
        ylim=(5.0, 43.0),
        xticks=[0, 1, 2, 3, 4, 5],
        yticks=[10, 20, 30, 40],
    )
    ax_a.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=False,
        fontsize=6.8,
        handlelength=1.25,
        labelspacing=0.22,
    )
    panel_letter(ax_a, "A", x=-0.22)

    # Panel B: Reversible transitions per chain (1-5 us, 10% Full)
    sub_ex = exch_rep[exch_rep["system"] == "M10O90D1"]
    bar_w = 0.30
    for st_idx, (state, x_center) in enumerate([("direct_DNA", 0.0), ("DNA_linked", 1.0)]):
        for sp_idx, (sp, color, off) in enumerate([("OCT4", COL_OCT4, -0.17), ("MED1", COL_MED1, 0.17)]):
            vals = (
                sub_ex[(sub_ex["species"] == sp) & (sub_ex["state"] == state)]
                .set_index("replicate")
                .reindex(REPS)["mean_transitions_4ns"]
                .to_numpy(float)
            )
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            xp = x_center + off
            ax_b.bar(
                xp, mean, width=bar_w, color=to_rgba(color, 0.88),
                edgecolor="black", lw=0.75, zorder=2,
            )
            ax_b.errorbar(
                xp, mean, yerr=sd, fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2.0, zorder=4,
            )
            ax_b.scatter(
                xp + rep_offsets(len(vals), 0.045), vals, s=14,
                facecolor="white", edgecolor="black", lw=0.65, zorder=6,
            )
    ax_b.set_yscale("log")
    ax_b.set(
        ylabel=r"Transitions / chain (1–5 $\mu$s)",
        xlim=(-0.52, 1.52),
        ylim=(1.5, 420.0),
        xticks=[0, 1],
        xticklabels=["Direct\nDNA", "DNA-\nlinked"],
        yticks=[10, 100],
    )
    ax_b.set_yticklabels(["10", "100"])
    ax_b.legend(
        handles=[
            Patch(facecolor=to_rgba(COL_OCT4, 0.88), edgecolor="black", lw=0.75, label="OCT4"),
            Patch(facecolor=to_rgba(COL_MED1, 0.88), edgecolor="black", lw=0.75, label="MED1"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=False,
        fontsize=6.8,
        handlelength=1.1,
        labelspacing=0.25,
    )
    panel_letter(ax_b, "B", x=-0.24)

    # Panel C: Contact-cutoff robustness (1.0, 1.2, 1.4 nm) for Full vs Split-2(807)
    cutoffs = [1.0, 1.2, 1.4]
    xs = np.arange(len(cutoffs), dtype=float)
    for sys_name, label, color, off in [
        ("M10O90D1", "Full", COL_FULL, -0.17),
        ("M10O90D1-S2", "S2(807)", COL_S807, 0.17),
    ]:
        for ci, c_nm in enumerate(cutoffs):
            vals = (
                cut_rep[(cut_rep["system"] == sys_name) & np.isclose(cut_rep["cutoff_nm"], c_nm)]
                .set_index("replicate")
                .reindex(REPS)["ALL_linked_d90_nm"]
                .to_numpy(float)
            )
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            xp = xs[ci] + off
            ax_c.bar(
                xp, mean, width=0.31, color=to_rgba(color, 0.88),
                edgecolor="black", lw=0.75, zorder=2,
            )
            ax_c.errorbar(
                xp, mean, yerr=sd, fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2.0, zorder=4,
            )
            ax_c.scatter(
                xp + rep_offsets(len(vals), 0.045), vals, s=14,
                facecolor="white", edgecolor="black", lw=0.65, zorder=6,
            )
    ax_c.set(
        xlabel="Contact cutoff (nm)",
        ylabel=r"DNA-linked $d_{90}$ (nm)",
        xlim=(-0.52, 2.52),
        ylim=(0.0, 38.0),
        xticks=xs,
        xticklabels=["1.0", "1.2", "1.4"],
        yticks=[0, 10, 20, 30],
    )
    ax_c.legend(
        handles=[
            Patch(facecolor=to_rgba(COL_FULL, 0.88), edgecolor="black", lw=0.75, label="Full"),
            Patch(facecolor=to_rgba(COL_S807, 0.88), edgecolor="black", lw=0.75, label="S2(807)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncols=2,
        columnspacing=0.6,
        frameon=False,
        fontsize=6.8,
        handlelength=1.05,
    )
    panel_letter(ax_c, "C", x=-0.22)
    save_fig(fig, "figS11_convergence_exchange_cutoff")


# =============================================================================
# S12: Species-resolved OCT4/MED1 radial profiles + C-term DNA binding & Bridging
# =============================================================================
def plot_s12_species_and_cterm_bridging() -> None:
    prof = pd.read_csv(REV_ANALYSIS / "R1_1_radial_density/tables/r1_1_radial_profiles_group.csv")
    lr_rep = pd.read_csv(REV_ANALYSIS / "R1_4_bridging/tables/r1_4_c1171_layers_reach_by_replicate.csv")
    br_rep = pd.read_csv(REV_ANALYSIS / "R1_4_bridging/tables/r1_4_bridging_by_replicate.csv")

    fig = plt.figure(figsize=(7.2, 5.55), constrained_layout=False)
    outer = fig.add_gridspec(
        2, 2, left=0.09, right=0.985, bottom=0.08, top=0.96,
        hspace=0.34, wspace=0.32, height_ratios=[1.12, 1.0],
    )

    # Panels A (OCT4) and B (MED1): stacked g_all(r) + f_linked(r) for Full vs S2(807)
    for col_idx, (sp, sp_label, letter) in enumerate([("OCT4", "OCT4", "A"), ("MED1", "MED1", "B")]):
        sub_gs = outer[0, col_idx].subgridspec(2, 1, hspace=0.14)
        g_ax = fig.add_subplot(sub_gs[0, 0])
        f_ax = fig.add_subplot(sub_gs[1, 0], sharex=g_ax)

        for sys_name, label, color, ls in [
            ("M10O90D1", "Full", COL_FULL, "-"),
            ("M10O90D1-S2", "S2(807)", COL_S807, "--"),
        ]:
            sg = prof[(prof["system"] == sys_name) & (prof["r_center_nm"] >= 1.5) & (prof["r_center_nm"] <= 39.5)].sort_values("r_center_nm")
            r_g = sg["r_center_nm"].to_numpy(float)
            gm = sg[f"{sp}_all_enrichment_mean"].to_numpy(float)
            gs = sg[f"{sp}_all_enrichment_sd"].to_numpy(float)
            g_ax.plot(r_g, gm, color=color, ls=ls, lw=1.4, label=label, zorder=3)
            g_ax.fill_between(r_g, np.maximum(gm - gs, 1e-2), gm + gs, color=color, alpha=0.14, lw=0, zorder=1)

            sf = prof[(prof["system"] == sys_name) & (prof["r_center_nm"] <= 39.5)].sort_values("r_center_nm")
            r_f = sf["r_center_nm"].to_numpy(float)
            fm = sf[f"{sp}_f_linked_mean"].to_numpy(float)
            fs = sf[f"{sp}_f_linked_sd"].to_numpy(float)
            f_ax.plot(r_f, fm, color=color, ls=ls, lw=1.4, zorder=3)
            f_ax.fill_between(r_f, np.clip(fm - fs, 0, 1), np.clip(fm + fs, 0, 1), color=color, alpha=0.14, lw=0, zorder=1)

        g_ax.axhline(1.0, color="#888888", ls=":", lw=0.75, zorder=0)
        g_ax.set_yscale("log")
        g_ax.set(
            ylabel=rf"{sp_label} $g_{{\mathrm{{all}}}}(r)$",
            xlim=(0, 40),
            ylim=(0.45, 50.0) if sp == "OCT4" else (0.5, 12.0),
            yticks=[1, 10],
        )
        g_ax.set_yticklabels(["1", "10"])
        g_ax.tick_params(axis="x", bottom=False, labelbottom=False)
        g_ax.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.45, labelspacing=0.22)
        panel_letter(g_ax, letter, x=-0.20, y=1.04)

        f_ax.set(
            xlabel="Nearest-DNA distance (nm)",
            ylabel=rf"{sp_label} $f_{{\mathrm{{linked}}}}(r)$",
            xlim=(0, 40),
            ylim=(-0.03, 1.06),
            yticks=[0.0, 0.5, 1.0],
        )

    # Panel C: N-terminal (F1) vs C-terminal (F2) fragment direct DNA contacts
    ax_c = fig.add_subplot(outer[1, 0])
    cut_sys = ["M10O90D1-S2_c518", "M10O90D1-S2", "M10O90D1-S2_c1171"]
    cut_labels = ["S2(518)\n(518 / 1,063)", "S2(807)\n(807 / 774)", "S2(1171)\n(1,171 / 410)"]
    xs_c = np.arange(len(cut_sys), dtype=float)
    for col_name, label, color, off in [
        ("frag1_direct_n", "N-term fragment (F1)", COL_MED1_LT, -0.175),
        ("frag2_direct_n", "C-term fragment (F2)", COL_MED1, 0.175),
    ]:
        for idx, sys_name in enumerate(cut_sys):
            vals = (
                lr_rep[lr_rep["system"] == sys_name]
                .set_index("replicate")
                .reindex(REPS)[col_name]
                .to_numpy(float)
            )
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            xp = xs_c[idx] + off
            ax_c.bar(
                xp, mean, width=0.31, color=to_rgba(color, 0.90),
                edgecolor="black", lw=0.75, zorder=2,
            )
            ax_c.errorbar(
                xp, mean, yerr=sd, fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2.0, zorder=4,
            )
            ax_c.scatter(
                xp + rep_offsets(len(vals), 0.045), vals, s=15,
                facecolor="white", edgecolor="black", lw=0.65, zorder=6,
            )
    ax_c.set(
        ylabel="Fragments contacting DNA / frame",
        xlim=(-0.55, 2.55),
        ylim=(0.0, 5.6),
        xticks=xs_c,
        xticklabels=cut_labels,
        yticks=[0, 1, 2, 3, 4, 5],
    )
    ax_c.tick_params(axis="x", labelsize=7.4)
    ax_c.legend(
        handles=[
            Patch(facecolor=to_rgba(COL_MED1_LT, 0.90), edgecolor="black", lw=0.75, label="N-term fragment (F1)"),
            Patch(facecolor=to_rgba(COL_MED1, 0.90), edgecolor="black", lw=0.75, label="C-term fragment (F2)"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.9,
        handlelength=1.1,
    )
    panel_letter(ax_c, "C", x=-0.20, y=1.04)

    # Panel D: Fraction of MED1 chains bridging >=2 distinct OCT4 components
    ax_d = fig.add_subplot(outer[1, 1])
    br_phys = br_rep[br_rep["mode"] == "physical"]
    br_sys = ["M10O90D1", "M10O90D1-S2_c518", "M10O90D1-S2", "M10O90D1-S2_c1171"]
    br_labels = ["Full", "S2\n(518)", "S2\n(807)", "S2\n(1171)"]
    br_cols = [COL_FULL, COL_S518, COL_S807, COL_S1171]
    xs_d = np.arange(len(br_sys), dtype=float)
    for idx, (sys_name, color) in enumerate(zip(br_sys, br_cols)):
        vals = (
            br_phys[br_phys["system"] == sys_name]
            .set_index("replicate")
            .reindex(REPS)["frac_med1_bridging_ge2_comp_all"]
            .to_numpy(float)
        )
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1))
        ax_d.bar(
            xs_d[idx], mean, width=0.52, color=to_rgba(color, 0.88),
            edgecolor="black", lw=0.75, zorder=2,
        )
        ax_d.errorbar(
            xs_d[idx], mean, yerr=sd, fmt="none", ecolor="black",
            elinewidth=0.8, capsize=2.2, zorder=4,
        )
        ax_d.scatter(
            xs_d[idx] + rep_offsets(len(vals), 0.06), vals, s=16,
            facecolor="white", edgecolor="black", lw=0.65, zorder=6,
        )
    ax_d.set(
        ylabel="MED1 fraction bridging\n≥2 OCT4 components",
        xlim=(-0.55, 3.55),
        ylim=(0.0, 0.62),
        xticks=xs_d,
        xticklabels=br_labels,
        yticks=[0.0, 0.2, 0.4, 0.6],
    )
    ax_d.tick_params(axis="x", labelsize=7.5)
    panel_letter(ax_d, "D", x=-0.20, y=1.04)

    save_fig(fig, "figS12_species_radial_and_cterm_bridging")


# =============================================================================
# S13: Physiological ionic strength (150 mM) robustness
# =============================================================================
def plot_s13_salt_150mM() -> None:
    rad = pd.read_csv(REV_ANALYSIS / "R1_5_salt_sensitivity/tables/r1_5_radial_profiles_group.csv")
    sc = pd.read_csv(REV_ANALYSIS / "R1_5_salt_sensitivity/tables/r1_5_scalar_summary_by_replicate.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)

    # Panel A: 150 mM g_all(r) for OCT4 vs MED1 in 10% Full
    rad150_full = rad[(rad["system"] == "M10O90D1_150mM") & (rad["r_nm"] >= 1.5) & (rad["r_nm"] <= 39.5)]
    for sp, color in [("OCT4", COL_OCT4), ("MED1", COL_MED1)]:
        sub = rad150_full[rad150_full["species"] == sp].sort_values("r_nm")
        r = sub["r_nm"].to_numpy(float)
        gm = sub["g_all_mean"].to_numpy(float)
        gs = sub["g_all_sd"].to_numpy(float)
        ax_a.plot(r, gm, color=color, lw=1.4, label=sp, zorder=3)
        ax_a.fill_between(r, np.maximum(gm - gs, 1e-2), gm + gs, color=color, alpha=0.14, lw=0, zorder=1)
    ax_a.axhline(1.0, color="#888888", ls=":", lw=0.75, zorder=0)
    ax_a.set_yscale("log")
    ax_a.set(
        xlabel="Nearest-DNA distance (nm)",
        ylabel=r"$g_{\mathrm{all}}(r)$ (150 mM)",
        xlim=(0, 40),
        ylim=(0.6, 15.0),
        yticks=[1, 10],
    )
    ax_a.set_yticklabels(["1", "10"])
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.35)
    panel_letter(ax_a, "A", x=-0.22)

    # Panel B: 150 mM f_linked(r) across OCT4-only, Full, S2(807)
    for sys_name, label, color, ls in [
        ("M0O100D1_150mM", "OCT4-only", COL_OCT4, "-"),
        ("M10O90D1_150mM", "Full", COL_FULL, "-"),
        ("M10O90D1-S2_150mM", "S2(807)", COL_S807, "--"),
    ]:
        sub = rad[(rad["system"] == sys_name) & (rad["species"] == "ALL") & (rad["r_nm"] <= 39.5)].sort_values("r_nm")
        r = sub["r_nm"].to_numpy(float)
        fm = sub["f_linked_mean"].to_numpy(float)
        fs = sub["f_linked_sd"].to_numpy(float)
        ax_b.plot(r, fm, color=color, ls=ls, lw=1.4, label=label, zorder=3)
        ax_b.fill_between(r, np.clip(fm - fs, 0, 1), np.clip(fm + fs, 0, 1), color=color, alpha=0.14, lw=0, zorder=1)
    ax_b.set(
        xlabel="Nearest-DNA distance (nm)",
        ylabel=r"$f_{\mathrm{linked}}(r)$ (150 mM)",
        xlim=(0, 40),
        ylim=(-0.03, 1.06),
        yticks=[0.0, 0.5, 1.0],
    )
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.9, handlelength=1.4, labelspacing=0.22)
    panel_letter(ax_b, "B", x=-0.22)

    # Panel C: 150 mM d90 (All protein vs DNA-linked), matching Fig 4C
    sys150 = ["M0O100D1_150mM", "M10O90D1_150mM", "M10O90D1-S2_150mM"]
    lbl150 = ["OCT4-\nonly", "Full", "S2\n(807)"]
    cols150 = [COL_OCT4, COL_FULL, COL_S807]
    xs = np.arange(len(sys150), dtype=float)
    all_means, link_means = [], []
    for idx, (sys_name, color) in enumerate(zip(sys150, cols150)):
        sub = sc[sc["system"] == sys_name].set_index("replicate").reindex(REPS)
        av = sub["ALL_all_d90"].to_numpy(float)
        lv = sub["ALL_linked_d90"].to_numpy(float)
        all_means.append(float(av.mean()))
        link_means.append(float(lv.mean()))

        ax_c.errorbar(idx, av.mean(), yerr=av.std(ddof=1), fmt="s", color=COL_GREY,
                      mec="black", mew=0.75, ms=4.2, elinewidth=0.8, capsize=2.0, zorder=4)
        ax_c.scatter(idx + rep_offsets(3, 0.06), av, s=16, marker="s",
                     facecolor="white", edgecolor=COL_GREY, lw=0.75, zorder=6)

        ax_c.errorbar(idx, lv.mean(), yerr=lv.std(ddof=1), fmt="o", color=color,
                      mec="black", mew=0.75, ms=4.4, elinewidth=0.8, capsize=2.0, zorder=4)
        ax_c.scatter(idx + rep_offsets(3, 0.06), lv, s=16, marker="o",
                     facecolor="white", edgecolor=color, lw=0.75, zorder=6)

    ax_c.plot(xs, all_means, color=COL_GREY, ls=":", lw=1.05, zorder=1)
    ax_c.plot(xs, link_means, color="#222222", ls="-", lw=1.1, zorder=1)
    ax_c.set(
        ylabel=r"$d_{90}$ from DNA (nm, 150 mM)",
        xlim=(-0.48, 2.48),
        ylim=(4.0, 46.5),
        xticks=xs,
        xticklabels=lbl150,
        yticks=[10, 20, 30, 40],
    )
    ax_c.tick_params(axis="x", labelsize=7.4)
    ax_c.legend(
        handles=[
            Line2D([0], [0], color=COL_GREY, ls=":", lw=1.05, marker="s", ms=4.2, mfc="white", mec=COL_GREY, mew=0.9, label="All protein"),
            Line2D([0], [0], color="#222222", ls="-", lw=1.1, marker="o", ms=4.2, mfc="white", mec="#222222", mew=0.9, label="DNA-linked"),
        ],
        loc="lower right",
        bbox_to_anchor=(0.99, 0.01),
        frameon=False,
        fontsize=6.8,
        handlelength=1.35,
        labelspacing=0.22,
    )
    panel_letter(ax_c, "C", x=-0.22)
    save_fig(fig, "figS13_salt_150mM_robustness")


# =============================================================================
# S14: Doubled-volume (2x) finite-size robustness (1x vs 2x 10% MED1 + DNA)
# =============================================================================
def plot_s14_system_size() -> None:
    rad = pd.read_csv(REV_ANALYSIS / "R1_2_system_size/tables/r1_2_size_radial_group.csv")
    sc = pd.read_csv(REV_ANALYSIS / "R1_2_system_size/tables/r1_2_size_scalar_by_replicate.csv")

    fig = plt.figure(figsize=(7.2, 3.25), constrained_layout=False)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.25, 1.0],
        left=0.095, right=0.985, bottom=0.16, top=0.94, wspace=0.34,
    )

    # Panel A: stacked g_all(r) (OCT4 & MED1) + f_linked(r) (ALL) for 1x (solid) vs 2x (dashed)
    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.14)
    g_ax = fig.add_subplot(sub_a[0, 0])
    f_ax = fig.add_subplot(sub_a[1, 0], sharex=g_ax)

    for sys_name, ls in [("M10O90D1", "-"), ("2x_M10O90D1", "--")]:
        sg = rad[(rad["system"] == sys_name) & (rad["r_nm"] >= 1.5) & (rad["r_nm"] <= 39.5)]
        for sp, color in [("OCT4", COL_OCT4), ("MED1", COL_MED1)]:
            s_sp = sg[sg["species"] == sp].sort_values("r_nm")
            r = s_sp["r_nm"].to_numpy(float)
            gm = s_sp["g_all_mean"].to_numpy(float)
            gsd = s_sp["g_all_sd"].to_numpy(float)
            g_ax.plot(r, gm, color=color, ls=ls, lw=1.35, zorder=3)
            if ls == "-":
                g_ax.fill_between(r, np.maximum(gm - gsd, 1e-2), gm + gsd, color=color, alpha=0.14, lw=0, zorder=1)

        sf = rad[(rad["system"] == sys_name) & (rad["species"] == "ALL") & (rad["r_nm"] <= 39.5)].sort_values("r_nm")
        r_f = sf["r_nm"].to_numpy(float)
        fm = sf["f_linked_mean"].to_numpy(float)
        fs = sf["f_linked_sd"].to_numpy(float)
        col_f = COL_FULL if ls == "-" else COL_S518
        lbl_f = r"1$\times$ ($L=82.7$ nm)" if ls == "-" else r"2$\times$ ($L=104.2$ nm)"
        f_ax.plot(r_f, fm, color=col_f, ls=ls, lw=1.45, label=lbl_f, zorder=3)
        f_ax.fill_between(r_f, np.clip(fm - fs, 0, 1), np.clip(fm + fs, 0, 1), color=col_f, alpha=0.14, lw=0, zorder=1)

    g_ax.axhline(1.0, color="#888888", ls=":", lw=0.75, zorder=0)
    g_ax.set_yscale("log")
    g_ax.set(ylabel=r"$g_{\mathrm{all}}(r)$", xlim=(0, 40), ylim=(0.5, 48.0), yticks=[1, 10])
    g_ax.set_yticklabels(["1", "10"])
    g_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    g_ax.legend(
        handles=[
            Line2D([0], [0], color=COL_OCT4, lw=1.35, ls="-", label=r"OCT4 (1$\times$)"),
            Line2D([0], [0], color=COL_MED1, lw=1.35, ls="-", label=r"MED1 (1$\times$)"),
            Line2D([0], [0], color=COL_OCT4, lw=1.35, ls="--", label=r"OCT4 (2$\times$)"),
            Line2D([0], [0], color=COL_MED1, lw=1.35, ls="--", label=r"MED1 (2$\times$)"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.03),
        ncols=2,
        columnspacing=0.65,
        handlelength=1.3,
        handletextpad=0.3,
        labelspacing=0.18,
        frameon=False,
        fontsize=6.6,
    )
    panel_letter(g_ax, "A", x=-0.18, y=1.04)

    f_ax.set(
        xlabel="Nearest-DNA distance (nm)",
        ylabel=r"$f_{\mathrm{linked}}(r)$",
        xlim=(0, 40),
        ylim=(-0.03, 1.06),
        yticks=[0.0, 0.5, 1.0],
    )
    f_ax.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.45, labelspacing=0.20)

    # Panel B: DNA-linked d90 (All, OCT4, MED1) comparing 1x vs 2x
    ax_b = fig.add_subplot(gs[0, 1])
    metrics = [
        ("ALL_linked_d90", "All\nprotein"),
        ("OCT4_linked_d90", "OCT4\nbeads"),
        ("MED1_linked_d90", "MED1\nbeads"),
    ]
    xs = np.arange(len(metrics), dtype=float)
    for sys_name, label, color, off in [
        ("M10O90D1", r"1$\times$ ($L=82.7$ nm)", COL_FULL, -0.175),
        ("2x_M10O90D1", r"2$\times$ ($L=104.2$ nm)", COL_S518, 0.175),
    ]:
        sub = sc[sc["system"] == sys_name].set_index("replicate").reindex(REPS)
        for idx, (col_name, _) in enumerate(metrics):
            vals = sub[col_name].to_numpy(float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            xp = xs[idx] + off
            ax_b.bar(
                xp, mean, width=0.31, color=to_rgba(color, 0.88),
                edgecolor="black", lw=0.75, zorder=2,
            )
            ax_b.errorbar(
                xp, mean, yerr=sd, fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2.0, zorder=4,
            )
            ax_b.scatter(
                xp + rep_offsets(len(vals), 0.045), vals, s=16,
                facecolor="white", edgecolor="black", lw=0.65, zorder=6,
            )
    ax_b.set(
        ylabel=r"DNA-linked $d_{90}$ (nm)",
        xlim=(-0.55, 2.55),
        ylim=(0.0, 48.0),
        xticks=xs,
        xticklabels=[m[1] for m in metrics],
        yticks=[0, 10, 20, 30, 40],
    )
    ax_b.tick_params(axis="x", labelsize=7.6)
    ax_b.legend(
        handles=[
            Patch(facecolor=to_rgba(COL_FULL, 0.88), edgecolor="black", lw=0.75, label=r"1$\times$ ($L=82.7$ nm)"),
            Patch(facecolor=to_rgba(COL_S518, 0.88), edgecolor="black", lw=0.75, label=r"2$\times$ ($L=104.2$ nm)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=False,
        fontsize=6.9,
        handlelength=1.1,
    )
    panel_letter(ax_b, "B", x=-0.20, y=1.02)
    save_fig(fig, "figS14_system_size_2x")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-s10", action="store_true")
    parser.add_argument("--only-s14", action="store_true")
    args = parser.parse_args()
    configure_style()
    if args.only_s10:
        plot_s10_ev_homopolymer()
    elif args.only_s14:
        plot_s14_system_size()
    else:
        plot_s10_ev_homopolymer()
        plot_s11_convergence_exchange_cutoff()
        plot_s12_species_and_cterm_bridging()
        plot_s13_salt_150mM()
        plot_s14_system_size()
    print(f"Wrote streamlined SI figures to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

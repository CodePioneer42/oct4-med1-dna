#!/usr/bin/env python3
"""Publication-style 6-panel comparison of concentration-matched 141.70 mM vs. 311.15 mM pure MED1 (+/-DNA).

Strictly imports palette and typography from figure_scripts/publication_style.py and preserves the
exact visual conventions of original Fig 1C and Fig 2A-C (unfilled -DNA vs. forest-green +DNA bars,
LAYERS palette for Direct/2nd/3rd+, open replicate circles + filled means +/- SD).

Outputs under revision_analysis/R2_3_slab_and_conc/figures/:
  - fig_r2_3_142mM_pure_med1.{pdf,png}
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

REPO_ROOT = Path(__file__).resolve().parents[2]
R23_DIR = Path(__file__).resolve().parent
TABLES_DIR = R23_DIR / "tables"
FIG_DIR = R23_DIR / "figures"
ORIG_TABLES = Path("/home/tjh/TJH/paper_analysis/outputs/tables")

sys.path.insert(0, str(REPO_ROOT / "figure_scripts"))
from publication_style import (
    AXIS_LABEL_SIZE,
    COLORS,
    CONDITIONS,
    FONT,
    LAYERS,
    LEGEND_SIZE,
    PANEL_LABEL_SIZE,
    TICK_LABEL_SIZE,
)

MED1_COL = COLORS["MED1"]       # #C05A24
OCT4_COL = COLORS["OCT4"]       # #1B4965
MIXED_COL = COLORS["mixed"]     # #007C83
DNA_GREEN = CONDITIONS["with_DNA"]  # #2D6A4F

COMP_SYSTEMS = ("M0O100", "M5O95", "M10O90", "M15O85", "M20O80", "M25O75", "M30O70", "M50O50")
COMP_X = np.array([0, 5, 10, 15, 20, 25, 30, 50], dtype=float)
REPS = ("work", "work-1", "work-2")


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.labelsize": AXIS_LABEL_SIZE - 0.7,
        "axes.titlesize": 9.2,
        "xtick.labelsize": TICK_LABEL_SIZE - 0.4,
        "ytick.labelsize": TICK_LABEL_SIZE - 0.4,
        "legend.fontsize": LEGEND_SIZE - 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def rep_offsets(n: int, spread: float = 0.08) -> np.ndarray:
    return np.linspace(-spread, spread, n) if n > 1 else np.zeros(1)


def draw_x_axis_break(ax: plt.Axes, x: float, lw: float = 0.75) -> None:
    tr = ax.get_xaxis_transform()
    ax.plot([x - 1.5, x + 1.5], [0, 0], transform=tr, color="white", lw=3.0, clip_on=False, zorder=9)
    for off in (-0.7, 0.7):
        ax.plot([x + off - 0.35, x + off + 0.35], [-0.022, 0.022], transform=tr,
                color="black", lw=lw, clip_on=False, zorder=10)


def draw_bar_with_reps(
    ax: plt.Axes,
    x: float,
    vals: np.ndarray,
    facecolor: str,
    *,
    width: float = 0.30,
    hatch: str | None = None,
    marker: str = "o",
) -> None:
    fc = "none" if facecolor == "none" else to_rgba(facecolor, 0.90)
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    ax.bar(x, mean, width=width, facecolor=fc, edgecolor="black", linewidth=0.95, hatch=hatch, zorder=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor="black", elinewidth=0.95, capsize=2.4, zorder=4)
    ax.scatter(x + rep_offsets(len(vals), width * 0.24), vals, s=16, facecolor="white",
               edgecolor="#222222", marker=marker, linewidth=0.7, zorder=5)


def main() -> int:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load new 142 mM vs 311 mM pure-MED1 tables
    rep = pd.read_csv(TABLES_DIR / "r2_3_pure_med1_by_replicate.csv")
    grp = pd.read_csv(TABLES_DIR / "r2_3_pure_med1_group.csv").set_index("system")
    ctr = pd.read_csv(TABLES_DIR / "r2_3_pure_med1_dna_contrasts.csv")
    blk = pd.read_csv(TABLES_DIR / "r2_3_pure_med1_blocks_1us_group.csv")
    rad = pd.read_csv(TABLES_DIR / "r2_3_pure_med1_f_linked_radial_group.csv")

    # Load canonical original balanced-design tables for composition & Fig 2 context
    cg = pd.read_csv(ORIG_TABLES / "balanced_cluster_group.csv")
    cg12 = cg[np.isclose(cg["cutoff_nm"], 1.2)].set_index("system")
    cr = pd.read_csv(ORIG_TABLES / "balanced_cluster_repeat.csv")
    cr12 = cr[np.isclose(cr["cutoff_nm"], 1.2)]
    fr = pd.read_csv(ORIG_TABLES / "balanced_frame_repeat.csv")
    mech = pd.read_csv(ORIG_TABLES / "mechanism_repeat.csv")

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.9))

    # =========================================================================
    # Panel A: Fig 1C composition context (-DNA LCC & Free chain, 142 vs 311 mM)
    # =========================================================================
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.7)

    x_142 = 62.0
    x_311 = 75.0
    x_series = np.append(COMP_X, x_142)

    lcc_series = np.array([cg12.loc[s, "largest_cluster_fraction_mean"] for s in COMP_SYSTEMS]
                          + [grp.loc["M50O0_142mM", "direct_lcc_frac_mean"]])
    lcc_sd = np.array([cg12.loc[s, "largest_cluster_fraction_sd"] for s in COMP_SYSTEMS]
                      + [grp.loc["M50O0_142mM", "direct_lcc_frac_sd"]])
    free_series = np.array([cg12.loc[s, "monomer_fraction_mean"] for s in COMP_SYSTEMS]
                           + [grp.loc["M50O0_142mM", "free_chain_frac_mean"]])
    free_sd = np.array([cg12.loc[s, "monomer_fraction_sd"] for s in COMP_SYSTEMS]
                       + [grp.loc["M50O0_142mM", "free_chain_frac_sd"]])

    # Subtle vertical divider before separate 311.15 mM reference (matching main Fig 2/3)
    ax.axvline(68.5, color="#B0B0B0", lw=0.75, ls=":", zorder=0)

    # 141.70 mM continuous series (0-50% + 100% at 141.70 mM)
    ax.plot(x_series, lcc_series, color="black", lw=1.25, zorder=2)
    ax.errorbar(x_series, lcc_series, yerr=lcc_sd, fmt="none", ecolor="black", elinewidth=0.8, capsize=2.3, zorder=3)
    ax.scatter(COMP_X, lcc_series[:-1], s=22, color="black", edgecolor="black", lw=0.5, zorder=4)
    ax.scatter([x_142], [lcc_series[-1]], s=36, color=MED1_COL, edgecolor="black", lw=0.8, zorder=5)
    for s, xi in zip(COMP_SYSTEMS, COMP_X):
        rv = cr12[cr12["system"] == s]["largest_cluster_fraction"].to_numpy(float)
        ax.scatter(xi + rep_offsets(len(rv), 0.75), rv, s=10, facecolor="white", edgecolor="black", lw=0.55, zorder=6)
    rv142 = rep[rep["system"] == "M50O0_142mM"]["direct_lcc_frac"].to_numpy(float)
    ax.scatter(x_142 + rep_offsets(len(rv142), 0.9), rv142, s=12, facecolor="white", edgecolor=MED1_COL, lw=0.75, zorder=6)

    # 311.15 mM separate reference point (unconnected)
    lcc_311 = grp.loc["M50O0", "direct_lcc_frac_mean"]
    lcc_311_sd = grp.loc["M50O0", "direct_lcc_frac_sd"]
    ax.errorbar([x_311], [lcc_311], yerr=[lcc_311_sd], fmt="D", color="#7F7F7F",
                markerfacecolor="#7F7F7F", markeredgecolor="black", markeredgewidth=0.75,
                markersize=5.4, elinewidth=0.8, capsize=2.3, zorder=5)

    # Free-chain fraction (right axis)
    ax2.plot(x_series, free_series, color="#4A5568", lw=1.0, ls="--", zorder=1)
    ax2.errorbar(x_series, free_series, yerr=free_sd, fmt="s", color="#4A5568",
                 markerfacecolor="white", markeredgecolor="#4A5568", markersize=3.8, elinewidth=0.7, capsize=2.0, zorder=3)
    ax2.scatter([x_311], [grp.loc["M50O0", "free_chain_frac_mean"]], s=22, marker="s",
                facecolor="white", edgecolor="#7F7F7F", lw=0.9, zorder=4)

    ax.annotate("0.48\n(142 mM)", xy=(x_142, lcc_series[-1]), xytext=(40.0, 0.44),
                fontsize=7.3, fontweight="bold", color=MED1_COL, ha="center",
                arrowprops=dict(arrowstyle="->", color=MED1_COL, lw=0.8, shrinkA=2, shrinkB=4))
    ax.annotate("0.98\n(311 mM)", xy=(x_311, lcc_311), xytext=(x_311 - 14.0, 0.90),
                fontsize=7.3, fontweight="bold", color="#555555", ha="center",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8, shrinkA=2, shrinkB=4))

    ax.set_xlim(-3.5, 81.5)
    ax.set_ylim(0.0, 1.07)
    ax2.set_ylim(0.0, 0.42)
    ax.set_xticks([0, 10, 20, 30, 40, 50, x_142, x_311])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "50", "100%\n142mM", "100%\n311mM"], fontsize=7.0)
    draw_x_axis_break(ax, 56.0, lw=0.75)
    draw_x_axis_break(ax2, 56.0, lw=0.75)
    ax.set_xlabel("MED1 molecule fraction (%)")
    ax.set_ylabel("Direct-protein LCC (left)")
    ax2.set_ylabel("Free-chain fraction (right)", color="#4A5568")
    ax.text(-0.15, 1.03, "A", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_a = [
        Line2D([0], [0], color="black", lw=1.2, marker="o", markersize=4.2, label="142 mM LCC"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor="#7F7F7F", markeredgecolor="black", markersize=4.6, label="311 mM ref."),
        Line2D([0], [0], color="#4A5568", lw=1.0, ls="--", marker="s", markerfacecolor="white", markersize=3.8, label="Free chain (R)"),
    ]
    ax.legend(handles=handles_a, frameon=False, loc="upper left", handlelength=1.5, borderaxespad=0.3)

    # =========================================================================
    # Panel B: Fig 2A style — Matched -DNA vs +DNA Direct-protein LCC
    # =========================================================================
    ax = axes[0, 1]
    pair_specs = [
        ("OCT4-\nonly", "M0O100", "M0O100D1", "orig"),
        ("10%\nMED1", "M10O90", "M10O90D1", "orig"),
        ("20%\nMED1", "M20O80", "M20O80D1", "orig"),
        ("MED1-only\n(142 mM)", "M50O0_142mM", "M50O0D1_142mM", "new"),
        ("MED1-only\n(311 mM)", "M50O0", "M50O0D1", "new"),
    ]
    ax.axvline(3.5, color="#B0B0B0", lw=0.75, ls=":", zorder=0)
    for idx, (lbl, s_m, s_p, src) in enumerate(pair_specs):
        if src == "orig":
            vm = cr12[cr12["system"] == s_m].set_index("replicate").reindex(REPS)["largest_cluster_fraction"].to_numpy(float)
            vp = cr12[cr12["system"] == s_p].set_index("replicate").reindex(REPS)["largest_cluster_fraction"].to_numpy(float)
        else:
            vm = rep[rep["system"] == s_m].set_index("replicate").reindex(REPS)["direct_lcc_frac"].to_numpy(float)
            vp = rep[rep["system"] == s_p].set_index("replicate").reindex(REPS)["direct_lcc_frac"].to_numpy(float)
        draw_bar_with_reps(ax, idx - 0.17, vm, CONDITIONS["without_DNA"], width=0.30)
        draw_bar_with_reps(ax, idx + 0.17, vp, CONDITIONS["with_DNA"], width=0.30)

        delta = float(np.mean(vp - vm))
        pct = 100.0 * float(np.mean((vp - vm) / vm))
        ytop = max(float(np.max(vm)), float(np.max(vp))) + 0.035
        if idx == 3:
            ax.text(idx, ytop + 0.015, f"+{delta:.2f}\n(+{pct:.0f}%)", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color=DNA_GREEN)
        elif idx == 4:
            ax.text(idx, 1.02, "Δ ≈ 0\n(ceiling)", ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold", color="#666666")
        else:
            ax.text(idx, ytop + 0.005, f"+{delta:.2f}", ha="center", va="bottom", fontsize=7.0, color="#333333")

    ax.set_xticks(range(len(pair_specs)))
    ax.set_xticklabels([p[0] for p in pair_specs], fontsize=7.2)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0.0, 1.19)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Direct-protein LCC fraction")
    ax.text(-0.15, 1.03, "B", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_b = [
        Patch(facecolor="none", edgecolor="black", lw=0.95, label="−DNA"),
        Patch(facecolor=to_rgba(DNA_GREEN, 0.90), edgecolor="black", lw=0.95, label="+DNA"),
    ]
    ax.legend(handles=handles_b, frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.9)

    # =========================================================================
    # Panel C: MED1 partner degree & K_MM single-phase dilution test
    # =========================================================================
    ax = axes[0, 2]
    ax_k = ax.twinx()
    ax_k.spines["right"].set_visible(True)
    ax_k.spines["right"].set_linewidth(0.7)

    deg_specs = [
        ("10%\nMED1", "M10O90", "M10O90D1", "orig"),
        ("20%\nMED1", "M20O80", "M20O80D1", "orig"),
        ("MED1-only\n(142 mM)", "M50O0_142mM", "M50O0D1_142mM", "new"),
        ("MED1-only\n(311 mM)", "M50O0", "M50O0D1", "new"),
    ]
    ax.axvline(2.5, color="#B0B0B0", lw=0.75, ls=":", zorder=0)
    for idx, (lbl, s_m, s_p, src) in enumerate(deg_specs):
        if src == "orig":
            vm = fr[fr["system"] == s_m].set_index("replicate").reindex(REPS)["MED1_protein_mean_degree"].to_numpy(float)
            vp = fr[fr["system"] == s_p].set_index("replicate").reindex(REPS)["MED1_protein_mean_degree"].to_numpy(float)
        else:
            vm = rep[rep["system"] == s_m].set_index("replicate").reindex(REPS)["deg_MED1"].to_numpy(float)
            vp = rep[rep["system"] == s_p].set_index("replicate").reindex(REPS)["deg_MED1"].to_numpy(float)
        draw_bar_with_reps(ax, idx - 0.17, vm, CONDITIONS["without_DNA"], width=0.30)
        draw_bar_with_reps(ax, idx + 0.17, vp, CONDITIONS["with_DNA"], width=0.30)
        if idx in (2, 3):
            pct = 100.0 * float(np.mean((vp - vm) / vm))
            ytop = max(float(np.max(vm)), float(np.max(vp))) + 0.25
            ax.text(idx + 0.17 if idx == 2 else idx + 0.12, ytop, f"+{pct:.0f}%", ha="center", va="bottom",
                    fontsize=7.4, fontweight="bold", color=DNA_GREEN if idx == 2 else "#555555")

    # Overlay K_MM = p_MM * V (x 10^3 nm^3) for pure MED1 regimes on right axis
    k_pts_x = [2 - 0.17, 2 + 0.17, 3 - 0.17, 3 + 0.17]
    k_sys = ["M50O0_142mM", "M50O0D1_142mM", "M50O0", "M50O0D1"]
    k_vals = [grp.loc[s, "K_MM_nm3_mean"] / 1e3 for s in k_sys]
    ax_k.scatter(k_pts_x, k_vals, s=42, marker="D", facecolor=MED1_COL, edgecolor="white", lw=0.8, zorder=7)
    ax_k.plot([k_pts_x[0], k_pts_x[2]], [k_vals[0], k_vals[2]], color=MED1_COL, lw=1.1, ls=":", zorder=6)
    ax_k.annotate(
        r"$K_{\mathrm{MM}}^{-\mathrm{DNA}}$" + "\n33.3 vs 33.0",
        xy=(1.83, 35.3),
        xytext=(1.68, 52.0),
        fontsize=6.7,
        color=MED1_COL,
        fontweight="bold",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
        arrowprops=dict(arrowstyle="->", color=MED1_COL, lw=0.85, shrinkA=1, shrinkB=3),
    )

    ax.set_xticks(range(len(deg_specs)))
    ax.set_xticklabels([d[0] for d in deg_specs], fontsize=7.2)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.0, 7.0)
    ax_k.set_ylim(0.0, 80.0)
    ax.set_ylabel("Protein partners per MED1 chain")
    ax_k.set_ylabel(r"$K_{\mathrm{MM}} = p_{\mathrm{MM}}V$ ($10^3\ \mathrm{nm}^3$)", color=MED1_COL)
    ax_k.tick_params(axis="y", colors=MED1_COL)
    ax.text(-0.15, 1.03, "C", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_c = [
        Patch(facecolor="none", edgecolor="black", lw=0.95, label="−DNA"),
        Patch(facecolor=to_rgba(DNA_GREEN, 0.90), edgecolor="black", lw=0.95, label="+DNA"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor=MED1_COL, markeredgecolor="white", markersize=5.5, label=r"$K_{\mathrm{MM}}$ (R)"),
    ]
    ax.legend(handles=handles_c, frameon=False, loc="upper left", ncol=3, handlelength=1.1, columnspacing=0.65)

    # =========================================================================
    # Panel D: Fig 2C style — DNA-neighborhood layers (+DNA)
    # =========================================================================
    ax = axes[1, 0]
    layer_specs = [
        ("10%\nMED1", "M10O90D1", "orig"),
        ("20%\nMED1", "M20O80D1", "orig"),
        ("MED1-only\n(142 mM)", "M50O0D1_142mM", "new"),
        ("MED1-only\n(311 mM)", "M50O0D1", "new"),
    ]
    ax.axvline(2.5, color="#B0B0B0", lw=0.75, ls=":", zorder=0)
    for idx, (lbl, sys_name, src) in enumerate(layer_specs):
        if src == "orig":
            sub = mech[mech["system"] == sys_name].set_index("replicate").reindex(REPS)
            cols = ["DNA_direct_physical_fraction", "DNA_second_physical_fraction", "DNA_third_plus_physical_fraction"]
        else:
            sub = rep[rep["system"] == sys_name].set_index("replicate").reindex(REPS)
            cols = ["direct_frac", "second_frac", "third_plus_frac"]
        for off, col_name, c_lay, mk in zip((-0.25, 0.0, 0.25), cols, LAYERS, ("o", "s", "^")):
            vals = sub[col_name].to_numpy(float)
            draw_bar_with_reps(ax, idx + off, vals, c_lay, width=0.22, marker=mk)
        tot = float(np.mean(sub[cols[0]] + sub[cols[1]] + sub[cols[2]]))
        ax.text(idx, 0.54, f"Σ={tot:.2f}", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color="#222222")

    ax.set_xticks(range(len(layer_specs)))
    ax.set_xticklabels([l[0] for l in layer_specs], fontsize=7.2)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.0, 0.69)
    ax.set_ylabel("Fraction of protein chains")
    ax.text(-0.15, 1.03, "D", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    handles_d = [
        Patch(facecolor=to_rgba(c, 0.90), edgecolor="black", lw=0.9, label=lb)
        for c, lb in zip(LAYERS, ("Direct", "2nd-order", "≥3rd-order"))
    ]
    ax.legend(handles=handles_d, frameon=False, loc="upper left", ncol=3, handlelength=1.1, columnspacing=0.65)

    # =========================================================================
    # Panel E: Radial DNA-linked fraction f_linked(r) & d90 separation
    # =========================================================================
    ax = axes[1, 1]
    for sys_name, col, ls, lbl in [
        ("M50O0D1_142mM", MED1_COL, "-", "MED1-only 142 mM (L = 97.5 nm)"),
        ("M50O0D1", "#555555", "--", "MED1-only 311 mM (L = 75.0 nm)"),
    ]:
        sub = rad[rad["system"] == sys_name].sort_values("r_nm")
        r = sub["r_nm"].to_numpy(float)
        m = sub["f_linked_mean"].to_numpy(float)
        s = sub["f_linked_sd"].to_numpy(float)
        ax.plot(r, m, color=col, lw=1.7, ls=ls, label=lbl, zorder=4)
        ax.fill_between(r, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=col, alpha=0.18, zorder=2)

    # Mark d90_linked and d90_all cleanly
    d90_l_142 = grp.loc["M50O0D1_142mM", "MED1_linked_d90_mean"]
    d90_a_142 = grp.loc["M50O0D1_142mM", "MED1_all_d90_mean"]
    d90_l_311 = grp.loc["M50O0D1", "MED1_linked_d90_mean"]
    d90_a_311 = grp.loc["M50O0D1", "MED1_all_d90_mean"]
    ax.axvline(d90_l_142, color=MED1_COL, lw=1.0, ls=":", zorder=3)
    ax.axvline(d90_l_311, color="#555555", lw=1.0, ls=":", zorder=3)

    ax.text(
        0.04, 0.06,
        f"142 mM: $d_{{90}}^{{\\mathrm{{lnk}}}}$ = {d90_l_142:.1f} vs. $d_{{90}}^{{\\mathrm{{all}}}}$ = {d90_a_142:.1f} nm\n"
        f"311 mM: $d_{{90}}^{{\\mathrm{{lnk}}}}$ = {d90_l_311:.1f} vs. $d_{{90}}^{{\\mathrm{{all}}}}$ = {d90_a_311:.1f} nm",
        transform=ax.transAxes, fontsize=7.0, va="bottom", ha="left", color="#333333",
    )

    ax.set_xlim(0, 45)
    ax.set_ylim(0.35, 1.04)
    ax.set_xlabel("Nearest-DNA distance $r$ (nm)")
    ax.set_ylabel(r"DNA-linked residue fraction $f_{\mathrm{linked}}(r)$")
    ax.text(-0.15, 1.03, "E", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.25), handlelength=1.6)

    # =========================================================================
    # Panel F: 1-us block convergence (0-5 us) + cutoff robustness
    # =========================================================================
    ax = axes[1, 2]
    ax.axvspan(-0.4, 0.5, color="#EFEFEF", zorder=0)
    ax.axvline(0.5, color="#888888", lw=0.8, ls=":", zorder=1)
    ax.text(0.05, 0.06, "Equil.\n(0–1 μs)", fontsize=6.8, color="#666666", ha="center", va="bottom")

    series_f = [
        ("M50O0D1_142mM", DNA_GREEN, "-", "o", "142 mM +DNA"),
        ("M50O0_142mM", MED1_COL, "--", "s", "142 mM −DNA"),
        ("M50O0D1", "#222222", "-", "^", "311 mM +DNA"),
        ("M50O0", "#777777", ":", "v", "311 mM −DNA"),
    ]
    bx = np.arange(5)
    for sys_name, col, ls, mk, lbl in series_f:
        sub = blk[blk["system"] == sys_name].sort_values("block_idx")
        ax.errorbar(bx, sub["direct_lcc_frac_mean"], yerr=sub["direct_lcc_frac_sd"],
                    color=col, lw=1.4, ls=ls, marker=mk, markersize=4.6,
                    markerfacecolor="white" if "−DNA" in lbl else col,
                    markeredgecolor=col, elinewidth=0.85, capsize=2.3, label=lbl, zorder=4)

    # Cutoff robustness note for 142 mM (+DNA vs -DNA)
    c10 = ctr[(ctr["conc_regime"] == "141.70 mM") & (ctr["metric"] == "direct_lcc_1p0")].iloc[0]
    c12 = ctr[(ctr["conc_regime"] == "141.70 mM") & (ctr["metric"] == "direct_lcc_frac")].iloc[0]
    c14 = ctr[(ctr["conc_regime"] == "141.70 mM") & (ctr["metric"] == "direct_lcc_1p4")].iloc[0]
    ax.text(
        0.98, 0.05,
        f"142 mM ΔLCC (+DNA vs −DNA):\n"
        f"1.0 nm: +{c10['delta_mean']:.2f} (+{c10['pct_mean']:.0f}%)\n"
        f"1.2 nm: +{c12['delta_mean']:.2f} (+{c12['pct_mean']:.0f}%)\n"
        f"1.4 nm: +{c14['delta_mean']:.2f} (+{c14['pct_mean']:.0f}%)",
        transform=ax.transAxes, fontsize=6.8, ha="right", va="bottom", color="#333333",
    )

    ax.set_xticks(bx)
    ax.set_xticklabels(["0–1", "1–2", "2–3", "3–4", "4–5"])
    ax.set_xlim(-0.4, 4.4)
    ax.set_ylim(0.0, 1.07)
    ax.set_xlabel("Trajectory block (μs)")
    ax.set_ylabel("Direct-protein LCC fraction")
    ax.text(-0.15, 1.03, "F", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.79), ncol=2,
              fontsize=6.7, handlelength=1.4, columnspacing=0.7)

    fig.tight_layout(w_pad=1.7, h_pad=1.6)
    fig.savefig(FIG_DIR / "fig_r2_3_142mM_pure_med1.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_r2_3_142mM_pure_med1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_r2_3_142mM_pure_med1.pdf'} and .png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

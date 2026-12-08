#!/usr/bin/env python3
"""Generate publication-quality figures for Reviewer 1 Comment 1.3."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
R1_3_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_3_DIR / "tables"
FIG_DIR = R1_3_DIR / "figures"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))

from trajectory_io import PALETTE


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "DejaVu Sans", "Arial"],
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.6,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} and .png", flush=True)


def plot_band(ax, x, y, sd, color, label=None, ls="-", lw=1.7, alpha_fill=0.16):
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    sdm = np.where(np.isfinite(sd[mask]), sd[mask], 0.0)
    ax.plot(xm, ym, color=color, linestyle=ls, linewidth=lw, label=label)
    ax.fill_between(xm, ym - sdm, ym + sdm, color=color, alpha=alpha_fill, linewidth=0)


def make_fig1_convergence(traces: pd.DataFrame, blocks: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8))

    minus_specs = [
        ("M0O100", "OCT4-only", "#1B4965"),
        ("M10O90", "10% MED1", "#007C83"),
        ("M20O80", "20% MED1", "#9B6D00"),
        ("M50O50", "50% MED1", "#E29450"),
        ("M50O0", "MED1-only (311 mM)", "#C05A24"),
    ]
    plus_specs = [
        ("M0O100D1", "OCT4-only + DNA", "#1B4965", "-"),
        ("M10O90D1", "10% Full + DNA", "#007C83", "-"),
        ("M10O90D1-S2", "10% Split-2 + DNA", "#007C83", "--"),
        ("M20O80D1", "20% MED1 + DNA", "#9B6D00", "-"),
        ("M50O0D1", "MED1-only + DNA (311 mM)", "#C05A24", "-"),
    ]

    # (A) -DNA LCC time trace 0-5 us
    ax = axes[0, 0]
    ax.axvspan(0, 1.0, color="#EEEEEE", zorder=0)
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    for sys_name, lbl, col in minus_specs:
        sub = traces[traces["system"] == sys_name].sort_values("window_100ns")
        plot_band(ax, sub["window_100ns"].to_numpy(), sub["direct_LCC_frac_mean"].to_numpy(),
                  sub["direct_LCC_frac_sd"].to_numpy(), col, label=lbl)
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("Direct-protein LCC fraction (−DNA)")
    ax.legend(frameon=False, loc="center right", fontsize=7.2)
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (B) +DNA DNA-linked fraction time trace 0-5 us
    ax = axes[0, 1]
    ax.axvspan(0, 1.0, color="#EEEEEE", zorder=0)
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    for sys_name, lbl, col, ls in plus_specs:
        sub = traces[traces["system"] == sys_name].sort_values("window_100ns")
        plot_band(ax, sub["window_100ns"].to_numpy(), sub["DNA_linked_frac_mean"].to_numpy(),
                  sub["DNA_linked_frac_sd"].to_numpy(), col, label=lbl, ls=ls)
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("DNA-linked chain fraction (+DNA)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (C) +DNA d90 time trace 0-5 us
    ax = axes[0, 2]
    ax.axvspan(0, 1.0, color="#EEEEEE", zorder=0)
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    for sys_name, lbl, col, ls in plus_specs:
        sub = traces[traces["system"] == sys_name].sort_values("window_100ns")
        plot_band(ax, sub["window_100ns"].to_numpy(), sub["ALL_linked_d90_nm_mean"].to_numpy(),
                  sub["ALL_linked_d90_nm_sd"].to_numpy(), col, label=lbl, ls=ls)
    ax.set_xlim(0, 5.0)
    ax.set_ylim(8, 42)
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel(r"DNA-linked $d_{90}$ (nm)")
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # Bottom row: 1-us block averages (0-1 eq vs 1-2, 2-3, 3-4, 4-5 prod)
    blk_x = np.arange(5)
    blk_labels = ["0–1\n(eq.)", "1–2", "2–3", "3–4", "4–5"]

    # (D) Direct-protein LCC blocks (+DNA)
    ax = axes[1, 0]
    ax.axvspan(-0.4, 0.45, color="#EEEEEE", zorder=0)
    for i, (sys_name, lbl, col, ls) in enumerate(plus_specs):
        sub = blocks[blocks["system"] == sys_name].sort_values("block_idx")
        off = (i - 2) * 0.08
        ax.errorbar(blk_x + off, sub["direct_LCC_frac_mean"], yerr=sub["direct_LCC_frac_sd"],
                    fmt="o-", color=col, linestyle=ls, markersize=4.2, capsize=2.2, lw=1.4, label=lbl)
    ax.set_xticks(blk_x)
    ax.set_xticklabels(blk_labels)
    ax.set_ylim(0.25, 1.05)
    ax.set_xlabel(r"Time block ($\mu$s)")
    ax.set_ylabel("Direct-protein LCC fraction (+DNA)")
    ax.text(-0.14, 1.03, "D", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (E) Direct DNA association blocks (+DNA)
    ax = axes[1, 1]
    ax.axvspan(-0.4, 0.45, color="#EEEEEE", zorder=0)
    for i, (sys_name, lbl, col, ls) in enumerate(plus_specs):
        sub = blocks[blocks["system"] == sys_name].sort_values("block_idx")
        off = (i - 2) * 0.08
        ax.errorbar(blk_x + off, sub["direct_DNA_frac_mean"], yerr=sub["direct_DNA_frac_sd"],
                    fmt="s-", color=col, linestyle=ls, markersize=4.0, capsize=2.2, lw=1.4, label=lbl)
    ax.set_xticks(blk_x)
    ax.set_xticklabels(blk_labels)
    ax.set_ylim(0.20, 0.55)
    ax.set_xlabel(r"Time block ($\mu$s)")
    ax.set_ylabel("Direct DNA-contacting fraction")
    ax.text(-0.14, 1.03, "E", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (F) d90 blocks (+DNA)
    ax = axes[1, 2]
    ax.axvspan(-0.4, 0.45, color="#EEEEEE", zorder=0)
    for i, (sys_name, lbl, col, ls) in enumerate(plus_specs):
        sub = blocks[blocks["system"] == sys_name].sort_values("block_idx")
        off = (i - 2) * 0.08
        ax.errorbar(blk_x + off, sub["ALL_linked_d90_nm_mean"], yerr=sub["ALL_linked_d90_nm_sd"],
                    fmt="o-", color=col, linestyle=ls, markersize=4.2, capsize=2.2, lw=1.4, label=lbl)
    ax.set_xticks(blk_x)
    ax.set_xticklabels(blk_labels)
    ax.set_ylim(8, 42)
    ax.set_xlabel(r"Time block ($\mu$s)")
    ax.set_ylabel(r"DNA-linked $d_{90}$ (nm)")
    ax.text(-0.14, 1.03, "F", transform=ax.transAxes, fontsize=11, fontweight="bold")

    fig.tight_layout(w_pad=1.6, h_pad=1.6)
    save_fig(fig, "fig_r1_3_convergence_traces_blocks")


def make_fig2_exchange_and_cutoff(
    ex: pd.DataFrame, acf: pd.DataFrame, cut: pd.DataFrame
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))

    # (A) Protein exchange transitions/chain over 1-5 us (DNA_linked vs direct_DNA, Full & Split-2)
    ax = axes[0, 0]
    cats = [
        ("M10O90D1", "OCT4", "Full\nOCT4"),
        ("M10O90D1", "MED1", "Full\nMED1"),
        ("M10O90D1-S2", "OCT4", "Split-2\nOCT4"),
        ("M10O90D1-S2", "MED1", "Split-2\nMED1"),
    ]
    x = np.arange(len(cats))
    w = 0.25
    ex_idx = ex.set_index(["system", "species", "state"])
    for off, st, col_m, col_s, lbl, bar_col in (
        (-w, "DNA_linked", "mean_transitions_4ns_mean", "mean_transitions_4ns_sd", "DNA-linked (4 ns)", "#1B4965"),
        (0.0, "DNA_linked", "mean_transitions_20ns_mean", "mean_transitions_20ns_sd", "DNA-linked (20 ns)", "#367FA5"),
        (w, "direct_DNA", "mean_transitions_4ns_mean", "mean_transitions_4ns_sd", "Direct DNA (4 ns)", "#C05A24"),
    ):
        vals = [float(ex_idx.loc[(s, sp, st), col_m]) for s, sp, _ in cats]
        sds = [float(ex_idx.loc[(s, sp, st), col_s]) for s, sp, _ in cats]
        ax.bar(x + off, vals, width=w, yerr=sds, capsize=2.5, color=bar_col, edgecolor="black", linewidth=0.75, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylabel(r"Mean state transitions / chain (1–5 $\mu$s)")
    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (B) State autocorrelation C(dt) in Full vs Split-2 (DNA_linked vs direct_DNA)
    ax = axes[0, 1]
    curve_specs = [
        ("M10O90D1", "OCT4", "DNA_linked", PALETTE["OCT4"], "-", "OCT4: DNA-linked (Full)"),
        ("M10O90D1", "MED1", "DNA_linked", PALETTE["MED1"], "-", "MED1: DNA-linked (Full)"),
        ("M10O90D1-S2", "MED1", "DNA_linked", PALETTE["ochre"], "--", "MED1: DNA-linked (Split-2)"),
        ("M10O90D1", "OCT4", "direct_DNA", PALETTE["OCT4"], ":", "OCT4: direct DNA (Full)"),
        ("M10O90D1", "MED1", "direct_DNA", PALETTE["MED1"], ":", "MED1: direct DNA (Full)"),
    ]
    for sys_name, sp, st, col, ls, lbl in curve_specs:
        sub = acf[(acf["system"] == sys_name) & (acf["species"] == sp) & (acf["state"] == st)].sort_values("lag_ns")
        plot_band(ax, sub["lag_ns"].to_numpy(), sub["autocorr_mean"].to_numpy(),
                  sub["autocorr_sd"].to_numpy(), col, label=lbl, ls=ls, lw=1.7)
    ax.set_xscale("log")
    ax.set_xlim(4, 1000)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    ax.set_xlabel("Lag time $\\Delta t$ (ns)")
    ax.set_ylabel("State autocorrelation $C(\\Delta t)$")
    ax.legend(frameon=False, loc="lower left", fontsize=7.2)
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (C) Contact cutoff sensitivity: DNA neighborhood layers (Full vs Split-2)
    ax = axes[1, 0]
    cut_idx = cut.set_index(["system", "cutoff_nm"])
    cutoffs = [1.0, 1.2, 1.4]
    cx = np.arange(len(cutoffs))
    w_c = 0.13
    layer_specs = [
        ("M10O90D1", "direct_DNA_chains", -2.5 * w_c, "#2D6A4F", None, "Direct (Full)"),
        ("M10O90D1-S2", "direct_DNA_chains", -1.5 * w_c, "#2D6A4F", "///", "Direct (Split-2)"),
        ("M10O90D1", "second_order_chains", -0.3 * w_c, "#52B788", None, "2nd-order (Full)"),
        ("M10O90D1-S2", "second_order_chains", 0.7 * w_c, "#52B788", "///", "2nd-order (Split-2)"),
        ("M10O90D1", "third_plus_chains", 1.9 * w_c, "#B7E4C7", None, r"$\geq$3rd-order (Full)"),
        ("M10O90D1-S2", "third_plus_chains", 2.9 * w_c, "#B7E4C7", "///", r"$\geq$3rd-order (Split-2)"),
    ]
    for sys_name, col, off, color, hatch, lbl in layer_specs:
        m = [float(cut_idx.loc[(sys_name, c), f"{col}_mean"]) for c in cutoffs]
        s = [float(cut_idx.loc[(sys_name, c), f"{col}_sd"]) for c in cutoffs]
        kw = dict(width=w_c, yerr=s, capsize=2.0, color=color, edgecolor="black", linewidth=0.72, label=lbl)
        if hatch:
            kw["hatch"] = hatch
        ax.bar(cx + off, m, **kw)
    ax.set_xticks(cx)
    ax.set_xticklabels([f"{c:.1f} nm" for c in cutoffs])
    ax.set_xlabel("Contact cutoff")
    ax.set_ylabel("Mean chain count per frame")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0, ncol=2)
    ax.set_ylim(0, 46)
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # (D) Contact cutoff sensitivity: d90 (All, OCT4, MED1) Full vs Split-2
    ax = axes[1, 1]
    d90_specs = [
        ("M10O90D1", "ALL_linked_d90_nm", PALETTE["ALL"], "o-", "All protein (Full)"),
        ("M10O90D1-S2", "ALL_linked_d90_nm", PALETTE["ALL"], "o--", "All protein (Split-2)"),
        ("M10O90D1", "OCT4_linked_d90_nm", PALETTE["OCT4"], "s-", "OCT4 (Full)"),
        ("M10O90D1-S2", "OCT4_linked_d90_nm", PALETTE["OCT4"], "s--", "OCT4 (Split-2)"),
        ("M10O90D1", "MED1_linked_d90_nm", PALETTE["MED1"], "^-", "MED1 (Full)"),
        ("M10O90D1-S2", "MED1_linked_d90_nm", PALETTE["MED1"], "^--", "MED1 (Split-2)"),
    ]
    for sys_name, col, color, fmt, lbl in d90_specs:
        m = [float(cut_idx.loc[(sys_name, c), f"{col}_mean"]) for c in cutoffs]
        s = [float(cut_idx.loc[(sys_name, c), f"{col}_sd"]) for c in cutoffs]
        ax.errorbar(cutoffs, m, yerr=s, fmt=fmt, color=color, markersize=5.5, capsize=3.0, lw=1.7, label=lbl)
    ax.set_xticks(cutoffs)
    ax.set_xticklabels([f"{c:.1f} nm" for c in cutoffs])
    ax.set_xlim(0.92, 1.48)
    ax.set_ylim(7, 38)
    ax.set_xlabel("Contact cutoff")
    ax.set_ylabel(r"DNA-linked $d_{90}$ (nm)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0, ncol=2)
    ax.text(-0.14, 1.03, "D", transform=ax.transAxes, fontsize=11, fontweight="bold")

    fig.tight_layout(w_pad=1.8, h_pad=1.6)
    save_fig(fig, "fig_r1_3_exchange_and_cutoff")


def main() -> int:
    configure_style()
    traces = pd.read_csv(TABLES_DIR / "r1_3_traces_100ns_group.csv")
    blocks = pd.read_csv(TABLES_DIR / "r1_3_blocks_1us_group.csv")
    ex = pd.read_csv(TABLES_DIR / "r1_3_exchange_group.csv")
    acf = pd.read_csv(TABLES_DIR / "r1_3_exchange_acf_group.csv")
    cut = pd.read_csv(TABLES_DIR / "r1_3_cutoff_sensitivity_group.csv")

    make_fig1_convergence(traces, blocks)
    make_fig2_exchange_and_cutoff(ex, acf, cut)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

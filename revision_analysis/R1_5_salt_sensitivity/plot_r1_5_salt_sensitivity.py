#!/usr/bin/env python3
"""Generate publication-quality figures for Reviewer 1 Comment 5 (150 mM vs. 82 mM salt).

Strictly reuses palette and typography from figure_scripts/publication_style.py.

Outputs under revision_analysis/R1_5_salt_sensitivity/figures/:
  1. fig_r1_5_salt_sensitivity.{pdf,png}  (2x3 primary figure for SI S14 / Response Fig R1.6):
     (A) DNA-neighborhood layers (Direct, 2nd-order, >=3rd-order) at 82 vs. 150 mM
     (B) Species-resolved direct + indirect DNA-linked chain fractions (OCT4 & MED1)
     (C) DNA-linked spatial reach d90 (All, OCT4, MED1): Full vs. Split-2 at 82 vs. 150 mM
     (D) Accessible-volume-normalized enrichment g_all(r) at 150 mM (core-periphery crossover)
     (E) Distance-dependent DNA-linked fraction f_linked(r): Full vs. Split-2 at 82 & 150 mM
     (F) Direct OCT4 cross-cluster bridging (Full vs. Split-2 at 82 vs. 150 mM)

  2. fig_r1_5_salt_convergence_exchange.{pdf,png}  (1x3 diagnostic figure):
     (A) 150 mM 1-us block convergence of DNA-linked chain fraction (0-5 us)
     (B) 150 mM 1-us block convergence of spatial reach d90_linked (0-5 us)
     (C) Direct-DNA vs. DNA-linked exchange rate at 82 vs. 150 mM
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
R15_DIR = Path(__file__).resolve().parent
TABLES_DIR = R15_DIR / "tables"
FIG_DIR = R15_DIR / "figures"

sys.path.insert(0, str(REPO_ROOT / "figure_scripts"))
from publication_style import (
    AXIS_LABEL_SIZE,
    COLORS,
    FONT,
    LAYERS,
    LEGEND_SIZE,
    MED1_REGIONS,
    OCT4_REGIONS,
    PANEL_LABEL_SIZE,
    TICK_LABEL_SIZE,
)

# Exact 261012_JCIM_checked / publication_style.py colors
FULL_COL = COLORS["mixed"]      # #007C83
SPLIT_COL = COLORS["MED1"]      # #C05A24
OCT4_COL = COLORS["OCT4"]       # #1B4965
OCT4_LIGHT = OCT4_REGIONS[1]    # #367FA5
MED1_COL = COLORS["MED1"]       # #C05A24
MED1_LIGHT = MED1_REGIONS[3]    # #E29450


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
        "font.size": 8.8,
        "axes.labelsize": AXIS_LABEL_SIZE - 0.6,
        "axes.titlesize": 9.4,
        "xtick.labelsize": TICK_LABEL_SIZE - 0.3,
        "ytick.labelsize": TICK_LABEL_SIZE - 0.3,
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


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} and .png", flush=True)


def rep_offsets(n: int, spread: float = 0.05) -> np.ndarray:
    return np.linspace(-spread, spread, n) if n > 1 else np.zeros(1)


def plot_band(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    sd: np.ndarray,
    color: str,
    label: str | None = None,
    ls: str = "-",
    lw: float = 1.8,
    alpha_fill: float = 0.14,
    zorder: int = 3,
) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    sdm = np.where(np.isfinite(sd[mask]), sd[mask], 0.0)
    ax.plot(xm, ym, color=color, linestyle=ls, linewidth=lw, label=label, zorder=zorder)
    ax.fill_between(xm, ym - sdm, ym + sdm, color=color, alpha=alpha_fill, linewidth=0, zorder=zorder - 1)


def get_rep_vals(rep: pd.DataFrame, base_sys: str, salt: float, col: str) -> np.ndarray:
    sub = rep[(rep["base_system"] == base_sys) & (np.isclose(rep["salt_mM"], salt))]
    return sub.sort_values("replicate")[col].to_numpy(dtype=float)


def get_grp_val(grp: pd.DataFrame, base_sys: str, salt: float, col: str) -> tuple[float, float]:
    row = grp[(grp["base_system"] == base_sys) & (np.isclose(grp["salt_mM"], salt))].iloc[0]
    return float(row[f"{col}_mean"]), float(row[f"{col}_sd"])


def make_fig1_primary(
    rep: pd.DataFrame,
    grp: pd.DataFrame,
    rad: pd.DataFrame,
    contrasts: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.9))

    # ------------------------------------------------------------------
    # (A) DNA-neighborhood layers: 82 mM vs. 150 mM across triad
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    systems = [
        ("M0O100D1", "OCT4-\nonly"),
        ("M10O90D1", "10%\nFull"),
        ("M10O90D1-S2", "10%\nSplit-2"),
    ]
    x_base = np.arange(len(systems), dtype=float) * 1.15
    w = 0.36
    salts = [(82.0, -w / 2 - 0.02, None), (150.0, +w / 2 + 0.02, "///")]

    for si, (bsys, _) in enumerate(systems):
        for salt, dx, hatch in salts:
            xc = x_base[si] + dx
            d_m, _ = get_grp_val(grp, bsys, salt, "direct_all_frac")
            s_m, _ = get_grp_val(grp, bsys, salt, "second_all_frac")
            t_m, _ = get_grp_val(grp, bsys, salt, "third_plus_all_frac")
            lnk_vals = get_rep_vals(rep, bsys, salt, "linked_all_frac")

            kw_bar = dict(width=w, edgecolor="#222222", linewidth=0.75, zorder=2)
            if hatch:
                kw_bar["hatch"] = hatch
            ax.bar(xc, d_m, bottom=0.0, color=LAYERS[0], **kw_bar)
            ax.bar(xc, s_m, bottom=d_m, color=LAYERS[1], **kw_bar)
            ax.bar(xc, t_m, bottom=d_m + s_m, color=LAYERS[2], **kw_bar)

            tot_m = float(np.mean(lnk_vals))
            tot_sd = float(np.std(lnk_vals, ddof=1))
            ax.errorbar(
                xc, tot_m, yerr=tot_sd, fmt="none", ecolor="black",
                elinewidth=0.9, capsize=2.3, zorder=4,
            )
            ax.scatter(
                xc + rep_offsets(len(lnk_vals), 0.055), lnk_vals,
                s=15, facecolor="white", edgecolor="#222222", linewidth=0.65, zorder=5,
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, lbl in systems])
    ax.set_ylim(0.0, 0.78)
    ax.set_ylabel("Protein chain fraction")
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    layer_handles = [
        Patch(facecolor=LAYERS[0], edgecolor="#222222", lw=0.7, label="Direct"),
        Patch(facecolor=LAYERS[1], edgecolor="#222222", lw=0.7, label="2nd-order"),
        Patch(facecolor=LAYERS[2], edgecolor="#222222", lw=0.7, label="≥3rd-order"),
        Patch(facecolor="white", edgecolor="#222222", lw=0.7, label="82 mM (solid)"),
        Patch(facecolor="white", edgecolor="#222222", lw=0.7, hatch="///", label="150 mM (hatched)"),
    ]
    ax.legend(handles=layer_handles, frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.2)

    # ------------------------------------------------------------------
    # (B) Species-resolved Direct + Indirect fractions in 10% Full vs Split-2
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    groups_b = [
        ("M10O90D1", 82.0, "Full\n82 mM"),
        ("M10O90D1-S2", 82.0, "Split-2\n82 mM"),
        ("M10O90D1", 150.0, "Full\n150 mM"),
        ("M10O90D1-S2", 150.0, "Split-2\n150 mM"),
    ]
    xb = np.array([0.0, 1.0, 2.35, 3.35])
    wb = 0.34
    for gi, (bsys, salt, _) in enumerate(groups_b):
        # OCT4 bar (left)
        xo = xb[gi] - wb / 2 - 0.02
        od, _ = get_grp_val(grp, bsys, salt, "direct_OCT4_frac")
        oi, _ = get_grp_val(grp, bsys, salt, "indirect_OCT4_frac")
        ol_reps = get_rep_vals(rep, bsys, salt, "linked_OCT4_frac")
        ax.bar(xo, od, width=wb, color=OCT4_COL, edgecolor="#222222", lw=0.7, zorder=2)
        ax.bar(xo, oi, bottom=od, width=wb, color=OCT4_LIGHT, edgecolor="#222222", lw=0.7, zorder=2)
        ax.errorbar(xo, float(np.mean(ol_reps)), yerr=float(np.std(ol_reps, ddof=1)),
                    fmt="none", ecolor="black", elinewidth=0.9, capsize=2.1, zorder=4)
        ax.scatter(xo + rep_offsets(len(ol_reps), 0.045), ol_reps,
                   s=14, facecolor="white", edgecolor="#222222", lw=0.65, zorder=5)

        # MED1 bar (right)
        xm = xb[gi] + wb / 2 + 0.02
        md, _ = get_grp_val(grp, bsys, salt, "direct_MED1_frac")
        mi, _ = get_grp_val(grp, bsys, salt, "indirect_MED1_frac")
        ml_reps = get_rep_vals(rep, bsys, salt, "linked_MED1_frac")
        ax.bar(xm, md, width=wb, color=MED1_COL, edgecolor="#222222", lw=0.7, zorder=2)
        ax.bar(xm, mi, bottom=md, width=wb, color=MED1_LIGHT, edgecolor="#222222", lw=0.7, zorder=2)
        ax.errorbar(xm, float(np.mean(ml_reps)), yerr=float(np.std(ml_reps, ddof=1)),
                    fmt="none", ecolor="black", elinewidth=0.9, capsize=2.1, zorder=4)
        ax.scatter(xm + rep_offsets(len(ml_reps), 0.045), ml_reps,
                   s=14, facecolor="white", edgecolor="#222222", lw=0.65, zorder=5)

    ax.axvline(1.675, color="#CCCCCC", linestyle=":", linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([g[2] for g in groups_b])
    ax.set_ylim(0.0, 0.88)
    ax.set_ylabel("Species chain fraction")
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    sp_handles = [
        Patch(facecolor=OCT4_COL, edgecolor="#222222", lw=0.7, label="OCT4 direct"),
        Patch(facecolor=OCT4_LIGHT, edgecolor="#222222", lw=0.7, label="OCT4 indirect"),
        Patch(facecolor=MED1_COL, edgecolor="#222222", lw=0.7, label="MED1 direct"),
        Patch(facecolor=MED1_LIGHT, edgecolor="#222222", lw=0.7, label="MED1 indirect"),
    ]
    ax.legend(handles=sp_handles, frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.1)

    # ------------------------------------------------------------------
    # (C) Spatial reach d90_linked: Full vs Split-2 at 82 mM vs 150 mM
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    sp_cols = [
        ("ALL_linked_d90", "All\nprotein"),
        ("OCT4_linked_d90", "OCT4"),
        ("MED1_linked_d90", "MED1"),
    ]
    xc_base = np.arange(len(sp_cols), dtype=float) * 1.48
    wc = 0.27
    bars_c = [
        ("M10O90D1", 82.0, -1.5 * wc - 0.03, FULL_COL, None),
        ("M10O90D1-S2", 82.0, -0.5 * wc - 0.01, SPLIT_COL, None),
        ("M10O90D1", 150.0, +0.5 * wc + 0.01, FULL_COL, "///"),
        ("M10O90D1-S2", 150.0, +1.5 * wc + 0.03, SPLIT_COL, "///"),
    ]
    ymax_c = 0.0
    for si, (col, _) in enumerate(sp_cols):
        for bsys, salt, dx, col_hex, hatch in bars_c:
            xp = xc_base[si] + dx
            vals = get_rep_vals(rep, bsys, salt, col)
            m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ymax_c = max(ymax_c, m + sd)
            kw = dict(width=wc, color=col_hex, edgecolor="#222222", lw=0.75, zorder=2)
            if hatch:
                kw["hatch"] = hatch
            ax.bar(xp, m, **kw)
            ax.errorbar(xp, m, yerr=sd, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0, zorder=4)
            ax.scatter(xp + rep_offsets(len(vals), 0.04), vals,
                       s=13, facecolor="white", edgecolor="#222222", lw=0.65, zorder=5)

        # Annotate Split-2 vs Full %delta with crisp bracket over each 82 mM and 150 mM pair
        for salt, x1, x2 in (
            (82.0, xc_base[si] - 1.5 * wc - 0.03, xc_base[si] - 0.5 * wc - 0.01),
            (150.0, xc_base[si] + 0.5 * wc + 0.01, xc_base[si] + 1.5 * wc + 0.03),
        ):
            csub = contrasts[(np.isclose(contrasts["salt_mM"], salt)) & (contrasts["metric"] == col)]
            if len(csub) == 1:
                pct = float(csub["pct_delta_mean"].iloc[0])
                f_top = float(csub["full_mean"].iloc[0] + csub["full_sd"].iloc[0])
                yb = f_top + 1.3
                ax.plot([x1, x1, x2, x2], [yb - 0.5, yb, yb, yb - 0.5], color="#333333", lw=0.75)
                ax.text(
                    0.5 * (x1 + x2), yb + 0.45, f"{pct:+.0f}%", ha="center", va="bottom",
                    fontsize=7.1, fontweight="bold", color="#222222",
                )

    ax.set_xticks(xc_base)
    ax.set_xticklabels([lbl for _, lbl in sp_cols])
    ax.set_ylim(0, max(45.5, ymax_c + 12.0))
    ax.set_ylabel(r"DNA-linked spatial reach $d_{90}$ (nm)")
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    c_handles = [
        Patch(facecolor=FULL_COL, edgecolor="#222222", lw=0.7, label="Full (82 mM)"),
        Patch(facecolor=SPLIT_COL, edgecolor="#222222", lw=0.7, label="Split-2 (82 mM)"),
        Patch(facecolor=FULL_COL, edgecolor="#222222", lw=0.7, hatch="///", label="Full (150 mM)"),
        Patch(facecolor=SPLIT_COL, edgecolor="#222222", lw=0.7, hatch="///", label="Split-2 (150 mM)"),
    ]
    ax.legend(handles=c_handles, frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)

    # ------------------------------------------------------------------
    # (D) 150 mM accessible-volume enrichment g_all(r): OCT4 vs MED1
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    r_lim = 38.0
    for bsys, ls, tag in (("M10O90D1", "-", "Full"), ("M10O90D1-S2", "--", "Split-2")):
        for sp, col in (("OCT4", OCT4_COL), ("MED1", MED1_COL)):
            sub = rad[
                (rad["base_system"] == bsys)
                & (np.isclose(rad["salt_mM"], 150.0))
                & (rad["species"] == sp)
                & (rad["r_nm"] <= r_lim)
            ].sort_values("r_nm")
            plot_band(
                ax,
                sub["r_nm"].to_numpy(),
                sub["g_all_mean"].to_numpy(),
                sub["g_all_sd"].to_numpy(),
                color=col, ls=ls, lw=1.8, alpha_fill=0.14 if ls == "-" else 0.08,
                label=f"{sp} ({tag})",
            )
    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, label="Bulk ($g=1$)")
    ax.set_yscale("log")
    ax.set_xlim(0, r_lim)
    ax.set_ylim(0.50, 22.0)
    ax.set_xlabel("Nearest-DNA distance $r$ (nm)")
    ax.set_ylabel(r"All-residue enrichment $g_{\mathrm{all}}(r)$ (150 mM)")
    ax.text(-0.14, 1.03, "D", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", ncol=1)

    # ------------------------------------------------------------------
    # (E) Radial DNA-linked fraction f_linked(r): 82 mM vs 150 mM (Full vs Split-2)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    e_specs = [
        ("M10O90D1", 82.0, FULL_COL, ":", 1.5, 0.07, "Full (82 mM)"),
        ("M10O90D1-S2", 82.0, SPLIT_COL, ":", 1.5, 0.07, "Split-2 (82 mM)"),
        ("M10O90D1", 150.0, FULL_COL, "-", 2.0, 0.16, "Full (150 mM)"),
        ("M10O90D1-S2", 150.0, SPLIT_COL, "-", 2.0, 0.16, "Split-2 (150 mM)"),
    ]
    for bsys, salt, col, ls, lw, af, lbl in e_specs:
        sub = rad[
            (rad["base_system"] == bsys)
            & (np.isclose(rad["salt_mM"], salt))
            & (rad["species"] == "ALL")
            & (rad["r_nm"] <= r_lim)
        ].sort_values("r_nm")
        plot_band(
            ax,
            sub["r_nm"].to_numpy(),
            sub["f_linked_mean"].to_numpy(),
            sub["f_linked_sd"].to_numpy(),
            color=col, ls=ls, lw=lw, alpha_fill=af, label=lbl,
        )
    ax.set_xlim(0, r_lim)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Nearest-DNA distance $r$ (nm)")
    ax.set_ylabel(r"DNA-linked fraction $f_{\mathrm{linked}}(r)$")
    ax.text(-0.14, 1.03, "E", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")

    # ------------------------------------------------------------------
    # (F) Direct OCT4 cross-cluster bridging: 82 mM vs 150 mM
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.7)

    xf = np.array([0.0, 0.85, 2.2, 3.05])
    wf = 0.34
    br_groups = [
        ("M10O90D1", 82.0, FULL_COL, None, "Full\n82 mM"),
        ("M10O90D1-S2", 82.0, SPLIT_COL, None, "Split-2\n82 mM"),
        ("M10O90D1", 150.0, FULL_COL, "///", "Full\n150 mM"),
        ("M10O90D1-S2", 150.0, SPLIT_COL, "///", "Split-2\n150 mM"),
    ]
    ymax_l = 0.0
    ymax_r = 0.0
    for gi, (bsys, salt, col_hex, hatch, _) in enumerate(br_groups):
        # Left bar: Fraction MED1 bridging >= 2 OCT4 components
        v_frac = get_rep_vals(rep, bsys, salt, "frac_med1_bridge_ge1")
        mf, sdf = float(np.mean(v_frac)), float(np.std(v_frac, ddof=1))
        ymax_l = max(ymax_l, mf + sdf)
        xl = xf[gi] - wf / 2 - 0.015
        kw = dict(width=wf, color=col_hex, edgecolor="#222222", lw=0.75, zorder=2)
        if hatch:
            kw["hatch"] = hatch
        ax.bar(xl, mf, **kw)
        ax.errorbar(xl, mf, yerr=sdf, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0, zorder=4)
        ax.scatter(xl + rep_offsets(len(v_frac), 0.04), v_frac,
                   s=13, facecolor="white", edgecolor="#222222", lw=0.65, zorder=5)

        # Right bar (on ax2): Cross-cluster co-contacted OCT4 pairs / frame
        v_cr = get_rep_vals(rep, bsys, salt, "sys_cross_cluster_pairs")
        mc, sdc = float(np.mean(v_cr)), float(np.std(v_cr, ddof=1))
        ymax_r = max(ymax_r, mc + sdc)
        xr = xf[gi] + wf / 2 + 0.015
        kw2 = dict(width=wf, color="white", edgecolor=col_hex, lw=1.35, zorder=2)
        if hatch:
            kw2["hatch"] = "///"
        ax2.bar(xr, mc, **kw2)
        ax2.errorbar(xr, mc, yerr=sdc, fmt="none", ecolor=col_hex, elinewidth=0.9, capsize=2.0, zorder=4)
        ax2.scatter(xr + rep_offsets(len(v_cr), 0.04), v_cr,
                    s=13, facecolor=col_hex, edgecolor="#222222", lw=0.55, zorder=5)

    ax.axvline(1.525, color="#CCCCCC", linestyle=":", linewidth=0.9)
    ax.set_xticks(xf)
    ax.set_xticklabels([g[4] for g in br_groups])
    ax.set_ylim(0.0, max(0.75, ymax_l * 1.32))
    ax2.set_ylim(0.0, max(45.0, ymax_r * 1.32))
    ax.set_ylabel("Frac. MED1 bridging ≥2 OCT4 comp.")
    ax2.set_ylabel("Cross-cluster OCT4 pairs / frame")
    ax.text(-0.14, 1.03, "F", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    f_handles = [
        Patch(facecolor=FULL_COL, edgecolor="#222222", lw=0.7, label="Bridging frac. (left)"),
        Patch(facecolor="white", edgecolor=FULL_COL, lw=1.2, label="Cross-cluster pairs (right)"),
    ]
    ax.legend(handles=f_handles, frameon=False, loc="upper right", handlelength=1.2)

    fig.tight_layout(w_pad=1.7, h_pad=1.6)
    save_fig(fig, "fig_r1_5_salt_sensitivity")


def make_fig2_convergence_exchange(
    blocks: pd.DataFrame,
    exch_rep: pd.DataFrame,
    exch_grp: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.65))

    blk_x = np.arange(5)
    blk_lbls = ["0–1\n(eq.)", "1–2", "2–3", "3–4", "4–5"]
    sys_specs = [
        ("M0O100D1", "OCT4-only + DNA", OCT4_COL, "-"),
        ("M10O90D1", "10% Full + DNA", FULL_COL, "-"),
        ("M10O90D1-S2", "10% Split-2 + DNA", SPLIT_COL, "--"),
    ]

    # (A) 150 mM 1-us blocks: DNA-linked fraction
    ax = axes[0]
    ax.axvspan(-0.42, 0.45, color="#EEEEEE", zorder=0)
    for i, (bsys, lbl, col, ls) in enumerate(sys_specs):
        sub = blocks[(blocks["base_system"] == bsys) & (np.isclose(blocks["salt_mM"], 150.0))].sort_values("block_idx")
        off = (i - 1) * 0.08
        ax.errorbar(
            blk_x + off, sub["linked_all_frac_mean"], yerr=sub["linked_all_frac_sd"],
            fmt="o", linestyle=ls, color=col, markersize=4.4, capsize=2.2, lw=1.5, label=lbl,
        )
    ax.set_xticks(blk_x)
    ax.set_xticklabels(blk_lbls)
    ax.set_ylim(0.0, 0.44)
    ax.set_xlabel(r"Time block ($\mu$s)")
    ax.set_ylabel("DNA-linked chain fraction (150 mM)")
    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.14, 1.03, "A", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # (B) 150 mM 1-us blocks: d90_linked
    ax = axes[1]
    ax.axvspan(-0.42, 0.45, color="#EEEEEE", zorder=0)
    for i, (bsys, lbl, col, ls) in enumerate(sys_specs):
        sub = blocks[(blocks["base_system"] == bsys) & (np.isclose(blocks["salt_mM"], 150.0))].sort_values("block_idx")
        off = (i - 1) * 0.08
        ax.errorbar(
            blk_x + off, sub["ALL_linked_d90_mean"], yerr=sub["ALL_linked_d90_sd"],
            fmt="s", linestyle=ls, color=col, markersize=4.2, capsize=2.2, lw=1.5, label=lbl,
        )
    ax.set_xticks(blk_x)
    ax.set_xticklabels(blk_lbls)
    ax.set_ylim(10.0, 35.0)
    ax.set_xlabel(r"Time block ($\mu$s)")
    ax.set_ylabel(r"DNA-linked $d_{90}$ (nm, 150 mM)")
    ax.text(-0.14, 1.03, "B", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    # (C) Exchange transitions (20-ns stride) in 10% Full: 82 vs 150 mM
    ax = axes[2]
    cats = [
        ("OCT4", "direct_DNA", "OCT4\ndirect DNA"),
        ("OCT4", "DNA_linked", "OCT4\nDNA-linked"),
        ("MED1", "direct_DNA", "MED1\ndirect DNA"),
        ("MED1", "DNA_linked", "MED1\nDNA-linked"),
    ]
    xe = np.arange(len(cats), dtype=float)
    we = 0.34
    ymax_e = 0.0
    for ci, (sp, st, _) in enumerate(cats):
        base_col = OCT4_COL if sp == "OCT4" else MED1_COL
        for salt, dx, hatch in ((82.0, -we / 2 - 0.02, None), (150.0, +we / 2 + 0.02, "///")):
            sub_r = exch_rep[
                (exch_rep["base_system"] == "M10O90D1")
                & (np.isclose(exch_rep["salt_mM"], salt))
                & (exch_rep["species"] == sp)
                & (exch_rep["state"] == st)
            ]
            vals = sub_r["trans_20ns"].to_numpy(dtype=float)
            m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ymax_e = max(ymax_e, m + sd)
            kw = dict(width=we, color=base_col, edgecolor="#222222", lw=0.75, zorder=2)
            if hatch:
                kw["hatch"] = hatch
            ax.bar(xe[ci] + dx, m, **kw)
            ax.errorbar(xe[ci] + dx, m, yerr=sd, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0, zorder=4)
            ax.scatter(xe[ci] + dx + rep_offsets(len(vals), 0.04), vals,
                       s=13, facecolor="white", edgecolor="#222222", lw=0.65, zorder=5)

    ax.set_xticks(xe)
    ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylim(0, max(45.0, ymax_e * 1.25))
    ax.set_ylabel("Transitions / chain (1–5 μs, 20-ns stride)")
    ax.text(-0.14, 1.03, "C", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    e_handles = [
        Patch(facecolor="#888888", edgecolor="#222222", lw=0.7, label="82 mM (solid)"),
        Patch(facecolor="#888888", edgecolor="#222222", lw=0.7, hatch="///", label="150 mM (hatched)"),
    ]
    ax.legend(handles=e_handles, frameon=False, loc="upper right", handlelength=1.2)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_r1_5_salt_convergence_exchange")


def main() -> int:
    configure_style()
    rep = pd.read_csv(TABLES_DIR / "r1_5_scalar_summary_by_replicate.csv")
    grp = pd.read_csv(TABLES_DIR / "r1_5_scalar_summary_group.csv")
    rad = pd.read_csv(TABLES_DIR / "r1_5_radial_profiles_group.csv")
    contrasts = pd.read_csv(TABLES_DIR / "r1_5_split_contrasts_by_salt.csv")
    blocks = pd.read_csv(TABLES_DIR / "r1_5_blocks_1us_group.csv")
    exch_rep = pd.read_csv(TABLES_DIR / "r1_5_exchange_by_replicate.csv")
    exch_grp = pd.read_csv(TABLES_DIR / "r1_5_exchange_group.csv")

    make_fig1_primary(rep, grp, rad, contrasts)
    make_fig2_convergence_exchange(blocks, exch_rep, exch_grp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

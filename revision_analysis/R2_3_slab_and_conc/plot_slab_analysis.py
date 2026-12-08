#!/usr/bin/env python3
"""Plot clean 2-part slab figure: (A) PyMOL start/end box views + (B) standard z-density profile.

Strictly matches /home/tjh/TJH/JCIM_revising/figure_scripts/publication_style.py
and /home/tjh/TJH/paper_analysis/render_snapshot_pymol.py aesthetics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import MDAnalysis as mda
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
TABLES_DIR = SCRIPT_DIR / "tables"
FIG_DIR = SCRIPT_DIR / "figures"
CACHE_DIR = SCRIPT_DIR / "cache"
TASK_DIR = Path("/home/tjh/TJH/JCIM_revising/revision_simulations/tasks/work/M50O0_slab")
FIG_SCRIPTS = Path("/home/tjh/TJH/JCIM_revising/figure_scripts")
sys.path.insert(0, str(FIG_SCRIPTS))

import publication_style as pub

LX_NM, LY_NM, LZ_NM = 60.0, 60.0, 300.0
N_CHAINS = 50
CHAIN_LEN = 1581


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [pub.FONT, "DejaVu Sans", "Arial"],
        "font.size": 9.2,
        "axes.labelsize": pub.AXIS_LABEL_SIZE,
        "axes.titlesize": 10.0,
        "xtick.labelsize": pub.TICK_LABEL_SIZE,
        "ytick.labelsize": pub.TICK_LABEL_SIZE,
        "legend.fontsize": pub.LEGEND_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def circular_center_z(z_nm: np.ndarray, lz: float) -> float:
    theta = (2.0 * np.pi / lz) * z_nm
    angle = float(np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta))))
    zc = (angle / (2.0 * np.pi)) * lz
    return zc + lz if zc < 0.0 else zc


def load_centered_box_coords(pdb_path: Path) -> np.ndarray:
    """Return (N, 3) float32 coordinates mapped to camera (X=z_cen, Y=x_cen, Z=y_cen) in nm."""
    u = mda.Universe(str(pdb_path))
    pos = u.atoms.positions.astype(np.float64) / 10.0
    x = np.mod(pos[:, 0], LX_NM) - 0.5 * LX_NM
    y = np.mod(pos[:, 1], LY_NM) - 0.5 * LY_NM
    z_raw = np.mod(pos[:, 2], LZ_NM)
    zc = circular_center_z(z_raw, LZ_NM)
    z = np.mod(z_raw - zc + 0.5 * LZ_NM, LZ_NM) - 0.5 * LZ_NM
    # Camera: horizontal = z [-150, 150], vertical = x [-30, 30], depth = y [-30, 30]
    return np.column_stack([z, x, y]).astype(np.float32)


def render_box_view(pdb_path: Path, tag: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_png = CACHE_DIR / f"slab_box_{tag}.png"
    if out_png.exists():
        print(f"Reusing cached PyMOL render: {out_png}", flush=True)
        return out_png

    coords = load_centered_box_coords(pdb_path)
    scene_path = CACHE_DIR / f"slab_box_{tag}.json"
    scene_path.with_suffix(".bin").write_bytes(coords.astype("<f4").tobytes())

    half_x, half_y = 152.0, 32.0  # exact 300 x 60 nm box + 2 nm breathing margin
    px_h = 480
    px_w = int(round(px_h * (half_x / half_y)))
    scene = {
        "output": str(out_png),
        "color": pub.COLORS["MED1"],
        "radius": 0.42,
        "half_span": [half_x, half_y],
        "pixels": [px_w, px_h],
        "chain_lengths": [CHAIN_LEN] * N_CHAINS,
    }
    scene_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

    pymol = shutil.which("pymol") or "/home/tjh/.local/bin/pymol"
    if not Path(pymol).exists():
        raise RuntimeError(f"PyMOL binary not found: {pymol}")

    env = dict(os.environ, SLAB_PYMOL_SCENE=str(scene_path))
    print(f"Ray rendering PyMOL slab box ({tag}) at {px_w}x{px_h}...", flush=True)
    res = subprocess.run(
        [pymol, "-cq", str(SCRIPT_DIR / "render_slab_pymol.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"PyMOL render failed ({tag}):\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return out_png


def draw_box_panel(ax: plt.Axes, png_path: Path, title_label: str, right_label: str = "") -> None:
    half_x, half_y = 152.0, 32.0
    img = plt.imread(png_path)
    ax.imshow(
        img,
        extent=(-half_x, half_x, -half_y, half_y),
        origin="upper",
        interpolation="lanczos",
        zorder=0,
    )
    # Crisp vector periodic simulation box frame (300 x 60 nm)
    box_rect = Rectangle(
        (-150.0, -30.0),
        300.0,
        60.0,
        fill=False,
        edgecolor="#404040",
        linewidth=0.95,
        zorder=5,
    )
    ax.add_patch(box_rect)

    ax.set_xlim(-152.0, 152.0)
    ax.set_ylim(-32.0, 32.0)
    ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([])

    # Place labels cleanly just above the top box border so zero protein beads are obscured
    ax.text(
        -150.0,
        33.5,
        title_label,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#222222",
    )
    if right_label:
        ax.text(
            150.0,
            33.5,
            right_label,
            ha="right",
            va="bottom",
            fontsize=8.3,
            color="#444444",
        )


def main() -> int:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((TABLES_DIR / "slab_metadata.json").read_text(encoding="utf-8"))
    profs = pd.read_csv(TABLES_DIR / "slab_z_profiles_windows.csv")
    box_mean = float(meta["box_mean_mM"])

    # Render start (t = 0 us) and end (t = 5 us) 3D orthographic box snapshots via PyMOL
    start_png = render_box_view(TASK_DIR / "start.pdb", "t0_start")
    end_png = render_box_view(TASK_DIR / "final.pdb", "t5_final")

    # Exact pixel-for-pixel vertical alignment of z in [-152, +152] nm across all three axes
    fig_w, fig_h = 7.4, 6.2
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, right = 0.11, 0.97
    ax_w = right - left
    # Exact figure-fraction height for 304 x 64 nm box at aspect=1
    box_h = ax_w * (fig_w / fig_h) * (64.0 / 304.0)

    y_bot = 0.10
    h_bot = 0.42
    y_mid = y_bot + h_bot + 0.065
    y_top = y_mid + box_h + 0.055

    ax_top = fig.add_axes([left, y_top, ax_w, box_h])
    ax_mid = fig.add_axes([left, y_mid, ax_w, box_h])
    ax_bot = fig.add_axes([left, y_bot, ax_w, h_bot])

    # Panel A: Initial (t = 0 us) and Final (t = 5 us) box views
    draw_box_panel(
        ax_top,
        start_png,
        r"Initial ($t = 0\ \mu$s)",
        right_label=r"$60 \times 60 \times 300\ \mathrm{nm}^3$ (50 full-length MED1)",
    )
    draw_box_panel(ax_mid, end_png, r"Final ($t = 5\ \mu$s)")
    ax_top.text(
        -0.105,
        1.12,
        "A",
        transform=ax_top.transAxes,
        fontsize=pub.PANEL_LABEL_SIZE,
        fontweight="bold",
    )
    # Crisp 50 nm scale bar in bottom-right of Final box with clean white backing
    ax_mid.add_patch(
        Rectangle((92.0, -27.5), 55.0, 17.0, facecolor="white", edgecolor="none", alpha=0.92, zorder=6)
    )
    ax_mid.plot([94.5, 144.5], [-23.5, -23.5], color="#222222", lw=1.8, zorder=7)
    ax_mid.text(
        119.5,
        -20.5,
        "50 nm",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#222222",
        zorder=7,
    )

    # Panel B: Standard z-axis concentration profile (clean minimal curves)
    sub_init = profs[profs["window"] == "0.00-0.05 us (init)"].sort_values("z_nm")
    prod_windows = ["1.0-2.0 us", "2.0-3.0 us", "3.0-4.0 us", "4.0-5.0 us"]
    z_vals = sub_init["z_nm"].to_numpy()
    prod_mat = np.vstack([
        profs[profs["window"] == w].sort_values("z_nm")["rho_cen_mM_mean"].to_numpy()
        for w in prod_windows
    ])
    prod_mean = prod_mat.mean(axis=0)
    prod_sd = prod_mat.std(axis=0, ddof=1)

    ax_bot.plot(
        z_vals,
        sub_init["rho_cen_mM_mean"].to_numpy(),
        color=pub.COLORS["neutral"],
        linestyle="--",
        lw=1.7,
        label=r"Initial slab ($0\text{–}0.05\ \mu$s)",
    )
    ax_bot.fill_between(
        z_vals,
        np.clip(prod_mean - prod_sd, 0.0, None),
        prod_mean + prod_sd,
        color=pub.COLORS["MED1"],
        alpha=0.22,
        linewidth=0.0,
    )
    ax_bot.plot(
        z_vals,
        prod_mean,
        color=pub.COLORS["MED1"],
        linestyle="-",
        lw=2.2,
        label=r"Production ($1\text{–}5\ \mu$s, mean $\pm$ block SD)",
    )
    ax_bot.axhline(
        box_mean,
        color="#666666",
        linestyle=":",
        lw=1.2,
        label=f"Uniform box mean ({box_mean:.1f} mM)",
    )

    ax_bot.set_xlim(-152.0, 152.0)
    ax_bot.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    ax_bot.set_ylim(0.0, 640.0)
    ax_bot.set_xlabel("Centered $z$ coordinate (nm)")
    ax_bot.set_ylabel("Residue concentration (mM)")
    ax_bot.legend(frameon=False, loc="upper right", fontsize=8.3, handlelength=2.1)
    ax_bot.text(
        -0.105,
        1.04,
        "B",
        transform=ax_bot.transAxes,
        fontsize=pub.PANEL_LABEL_SIZE,
        fontweight="bold",
    )

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig_r2_3_med1_slab_dispersion.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated {FIG_DIR / 'fig_r2_3_med1_slab_dispersion.pdf'} and .png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compute per-chain PBC-unwrapped Rg distributions for MOFF vs pure-EV
homopolymer (*_ev) across matched compositions (10%, 25%, plus 20% MOFF)
for S10 Panel C.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import MDAnalysis as mda
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV_COMMON = Path(__file__).resolve().parents[1] / "revision_analysis" / "common"
REV_TASKS = Path(__file__).resolve().parents[1] / "simulation" / "revision" / "tasks"
ORIG_TASKS = Path("/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731/tasks")
OUT_NPZ = HERE / "outputs" / "rg_distributions_moff_vs_ev.npz"
OUT_JSON = HERE / "outputs" / "rg_distributions_summary.json"
sys.path.insert(0, str(REV_COMMON))

from trajectory_io import SAMPLED_FRAMES, load_molecule_layout

REPS = ("work", "work-1", "work-2")
BOX_BY_SYS = {
    "M10O90": 82.668389,
    "M10O90_ev": 82.668389,
    "M20O80": 89.129336,
    "M25O75": 92.035503,
    "M25O75_ev": 92.035503,
}


def compute_one(args: tuple[str, str, bool]) -> tuple[str, np.ndarray, np.ndarray]:
    system, rep, is_ev = args
    tdir = (REV_TASKS if is_ev else ORIG_TASKS) / rep / system
    layout = load_molecule_layout(tdir)
    L = BOX_BY_SYS[system]
    u = mda.Universe(str(tdir / "start.pdb"), str(tdir / "output.dcd"), topology_format="PDB", format="DCD")
    if is_ev:
        # 1.5 us trajectory (1500 frames @ 1 ns); production steady state 0.5-1.5 us (frames 501..1500)
        n_tot = len(u.trajectory)
        frames = range(501, n_tot + 1, 2)
    else:
        frames = SAMPLED_FRAMES[::2]  # 500 frames across 1-5 us (50,000 chains/rep)

    med1_slices = []
    oct4_slices = []
    for m in layout.protein_mol_indices:
        s, e = int(layout.starts[m]), int(layout.stops[m])
        length = e - s
        if length > 1000:
            med1_slices.append((s, e))
        else:
            oct4_slices.append((s, e))

    rg_med1: list[float] = []
    rg_oct4: list[float] = []
    for frame in frames:
        u.trajectory[frame - 1]
        pos = u.atoms.positions.astype(np.float64) / 10.0  # nm
        for s, e in med1_slices:
            c = pos[s:e]
            d = np.diff(c, axis=0)
            d -= np.round(d / L) * L
            unw = np.empty_like(c)
            unw[0] = c[0]
            unw[1:] = c[0] + np.cumsum(d, axis=0)
            centered = unw - unw.mean(axis=0)
            rg_med1.append(float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))))
        for s, e in oct4_slices:
            c = pos[s:e]
            d = np.diff(c, axis=0)
            d -= np.round(d / L) * L
            unw = np.empty_like(c)
            unw[0] = c[0]
            unw[1:] = c[0] + np.cumsum(d, axis=0)
            centered = unw - unw.mean(axis=0)
            rg_oct4.append(float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))))
    return system, np.asarray(rg_oct4, dtype=np.float32), np.asarray(rg_med1, dtype=np.float32)


def main() -> int:
    jobs = [
        ("M10O90", r, False) for r in REPS
    ] + [
        ("M20O80", r, False) for r in REPS
    ] + [
        ("M25O75", r, False) for r in REPS
    ] + [
        ("M10O90_ev", "work", True),
        ("M25O75_ev", "work", True),
    ]
    pooled: dict[str, list[np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for sys_name, o_arr, m_arr in ex.map(compute_one, jobs):
            pooled.setdefault(f"{sys_name}__OCT4", []).append(o_arr)
            pooled.setdefault(f"{sys_name}__MED1", []).append(m_arr)

    arrays = {k: np.concatenate(v) for k, v in pooled.items()}
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **arrays)

    summary = {}
    for k, arr in sorted(arrays.items()):
        summary[k] = {
            "n_samples": int(len(arr)),
            "mean_nm": float(arr.mean()),
            "sd_nm": float(arr.std(ddof=1)),
            "median_nm": float(np.median(arr)),
            "p10_nm": float(np.quantile(arr, 0.10)),
            "p90_nm": float(np.quantile(arr, 0.90)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

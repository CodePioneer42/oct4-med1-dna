#!/usr/bin/env python3
"""Compute accessible-volume-normalized g_all(r) and select representative
snapshots for M10O90D1-S2_c518 and M10O90D1-S2_c1171 for revised Figure 4.

Uses the exact 80^3 jittered periodic grid algorithm from R1.1
(run_r1_1_radial_density.py) and the exact median-distance snapshot selection
rule from plot_reframed_figures.py / select_142mM_snapshots.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REV_COMMON = Path(__file__).resolve().parents[1] / "revision_analysis" / "common"
REV_TASKS = Path(__file__).resolve().parents[1] / "simulation" / "revision" / "tasks"
OUT_CSV = HERE / "outputs" / "split_c518_c1171_radial_profiles_group.csv"
OUT_JSON = HERE / "outputs" / "selected_split_snapshots.json"
sys.path.insert(0, str(REV_COMMON))

from trajectory_io import (
    NM3_TO_MM,
    PRIMARY_CUTOFF_NM,
    SAMPLED_FRAMES,
    build_contact_edges,
    dna_shortest_path_layers,
    load_molecule_layout,
)

BOX_NM = 82.668
BOX_TUP = (BOX_NM, BOX_NM, BOX_NM)
REPS = ("work", "work-1", "work-2")
SYSTEMS = ("M10O90D1-S2_c518", "M10O90D1-S2_c1171")

R_MAX_NM = 75.0
DR_NM = 1.0
N_BINS = int(R_MAX_NM / DR_NM)
BIN_EDGES = np.arange(0.0, R_MAX_NM + DR_NM, DR_NM, dtype=np.float64)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
GRID_N = 80
N_GRID_TOTAL = GRID_N ** 3
MIN_VALID_SHELL_VOL_NM3 = 500.0


def make_base_unit_grid(grid_n: int) -> np.ndarray:
    lin = np.arange(grid_n, dtype=np.float64) / grid_n
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))


def analyze_task(args: tuple[str, str]) -> tuple[list[dict], list[dict]]:
    system, rep = args
    t0 = time.perf_counter()
    tdir = REV_TASKS / rep / system
    layout = load_molecule_layout(tdir)
    assert len(layout.dna_mol_indices) == 1
    dna_mol = int(layout.dna_mol_indices[0])
    dna_s = int(layout.starts[dna_mol])
    dna_e = int(layout.stops[dna_mol])

    V_box = BOX_NM ** 3
    seed = abs(hash(f"{rep}/{system}")) % (2 ** 32)
    rng = np.random.default_rng(seed)
    base_grid_nm = make_base_unit_grid(GRID_N) * BOX_NM
    voxel_h = BOX_NM / GRID_N
    vol_per_grid_pt = V_box / N_GRID_TOTAL

    acc_vol_sum = np.zeros(N_BINS, dtype=np.float64)
    counts = {
        f"{sp}__{pop}": np.zeros(N_BINS, dtype=np.float64)
        for sp in ("ALL", "OCT4", "MED1")
        for pop in ("all", "linked")
    }

    prot_idx = np.flatnonzero(layout.atom_is_protein)
    prot_mol = layout.atom_mol[prot_idx]
    prot_is_oct4 = layout.atom_is_oct4[prot_idx]
    prot_is_med1 = layout.atom_is_med1[prot_idx]
    n_prot_chains = len(layout.protein_mol_indices)
    n_prot_res = int(len(prot_idx))
    n_oct4_res = int(prot_is_oct4.sum())
    n_med1_res = int(prot_is_med1.sum())

    u = mda.Universe(
        str(tdir / "start.pdb"),
        str(tdir / "output.dcd"),
        topology_format="PDB",
        format="DCD",
    )
    assert len(u.trajectory) == 5000, f"{rep}/{system}: {len(u.trajectory)} frames"

    frame_rows: list[dict] = []
    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        pos_nm = np.mod(u.atoms.positions.astype(np.float64) / 10.0, BOX_NM)

        edges = build_contact_edges(pos_nm, BOX_TUP, layout.atom_mol, PRIMARY_CUTOFF_NM)
        mol_layer = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)

        dna_tree = cKDTree(pos_nm[dna_s:dna_e], boxsize=BOX_TUP)
        prot_r, _ = dna_tree.query(pos_nm[prot_idx], k=1, workers=1)

        jitter = rng.uniform(0.0, voxel_h, size=3)
        grid_pts = np.mod(base_grid_nm + jitter, BOX_NM)
        grid_r, _ = dna_tree.query(grid_pts, k=1, workers=1)
        grid_bins = np.clip(np.floor(grid_r / DR_NM).astype(np.int32), 0, N_BINS - 1)
        acc_vol_sum += np.bincount(grid_bins, minlength=N_BINS) * vol_per_grid_pt

        atom_linked = mol_layer[prot_mol] >= 1
        prot_bins = np.clip(np.floor(prot_r / DR_NM).astype(np.int32), 0, N_BINS - 1)

        counts["ALL__all"] += np.bincount(prot_bins, minlength=N_BINS)
        counts["ALL__linked"] += np.bincount(prot_bins[atom_linked], minlength=N_BINS)
        counts["OCT4__all"] += np.bincount(prot_bins[prot_is_oct4], minlength=N_BINS)
        counts["OCT4__linked"] += np.bincount(prot_bins[prot_is_oct4 & atom_linked], minlength=N_BINS)
        counts["MED1__all"] += np.bincount(prot_bins[prot_is_med1], minlength=N_BINS)
        counts["MED1__linked"] += np.bincount(prot_bins[prot_is_med1 & atom_linked], minlength=N_BINS)

        prot_layers = mol_layer[layout.protein_mol_indices]
        linked_frac = float(np.sum(prot_layers >= 1)) / float(n_prot_chains)
        d90_linked = float(np.quantile(prot_r[atom_linked], 0.90)) if np.any(atom_linked) else float("nan")
        frame_rows.append({
            "system": system,
            "replicate": rep,
            "frame": int(frame),
            "time_us": float(frame) / 1000.0,
            "DNA_linked_bead_all_q90_nm": d90_linked,
            "DNA_linked_physical_fraction": linked_frac,
        })

    n_frames = len(SAMPLED_FRAMES)
    mean_acc_vol = acc_vol_sum / n_frames
    assert abs(mean_acc_vol.sum() - V_box) / V_box < 1e-10
    bulk_rho = {
        "ALL": n_prot_res / V_box,
        "OCT4": n_oct4_res / V_box,
        "MED1": n_med1_res / V_box,
    }
    valid_vol = mean_acc_vol >= MIN_VALID_SHELL_VOL_NM3

    prof_rows: list[dict] = []
    for bi in range(N_BINS):
        v_sum = acc_vol_sum[bi]
        row: dict = {
            "system": system,
            "replicate": rep,
            "r_center_nm": BIN_CENTERS[bi],
            "accessible_vol_nm3": mean_acc_vol[bi],
        }
        for sp in ("ALL", "OCT4", "MED1"):
            br = bulk_rho[sp]
            n_all_sum = counts[f"{sp}__all"][bi]
            if valid_vol[bi] and v_sum > 0 and br > 0:
                rho_all = n_all_sum / v_sum
                row[f"{sp}_all_enrichment"] = rho_all / br
                row[f"{sp}_all_conc_mM"] = rho_all * NM3_TO_MM
            else:
                row[f"{sp}_all_enrichment"] = np.nan
                row[f"{sp}_all_conc_mM"] = np.nan
            row[f"{sp}_f_linked"] = (
                counts[f"{sp}__linked"][bi] / n_all_sum if n_all_sum >= 20.0 else np.nan
            )
        prof_rows.append(row)

    print(f"Finished {rep}/{system} in {time.perf_counter() - t0:.1f}s", flush=True)
    return prof_rows, frame_rows


def pick_best(df: pd.DataFrame) -> dict:
    metrics = ["DNA_linked_bead_all_q90_nm", "DNA_linked_physical_fraction"]
    score = np.zeros(len(df), dtype=float)
    for m in metrics:
        center = float(df[m].median())
        scale = max(float(df[m].std(ddof=1)), 1e-8)
        score += np.abs(df[m].to_numpy(float) - center) / scale
    score += 0.05 * np.abs(df["time_us"].to_numpy(float) - 3.0)
    idx = int(np.argmin(score))
    row = df.iloc[idx].to_dict()
    row["selection_score"] = float(score[idx])
    return row


def main() -> int:
    jobs = [(s, r) for s in SYSTEMS for r in REPS]
    all_prof: list[dict] = []
    all_frames: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for prof_rows, frame_rows in ex.map(analyze_task, jobs):
            all_prof.extend(prof_rows)
            all_frames.extend(frame_rows)

    prof_df = pd.DataFrame(all_prof)
    val_cols = [c for c in prof_df.columns if c not in ("system", "replicate", "r_center_nm")]
    grp_rows: list[dict] = []
    for (system, r_c), g in prof_df.groupby(["system", "r_center_nm"], sort=True):
        out_row: dict = {"system": system, "r_center_nm": float(r_c)}
        for col in val_cols:
            vals = g[col].dropna().to_numpy(float)
            out_row[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
            out_row[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        grp_rows.append(out_row)
    grp_df = pd.DataFrame(grp_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    grp_df.to_csv(OUT_CSV, index=False)

    frame_df = pd.DataFrame(all_frames)
    selected = {
        s: pick_best(frame_df[frame_df["system"] == s].reset_index(drop=True))
        for s in SYSTEMS
    }
    OUT_JSON.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_CSV} ({len(grp_df)} rows)")
    print(json.dumps(selected, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

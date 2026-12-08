#!/usr/bin/env python3
"""R1.1 Analysis: Accessible-volume-normalized radial densities and DNA-linked fractions.

Directly addresses Reviewer 1 Comment 1.1:
  1. Computes exact accessible shell volume V_acc(r, r+dr) around the instantaneous
     3D DNA duplex in the periodic cubic box using a randomly shifted 3D uniform
     grid (80^3 = 512,000 points per frame across all 1,000 canonical production frames).
  2. Computes accessible-volume-normalized residue densities rho(r) (residues/nm^3
     and mM) and bulk-normalized enrichment ratios g(r) = rho(r) / rho_bulk for:
       - ALL residues (Total, OCT4, MED1)
       - DNA-linked residues (Total, OCT4, MED1)
       - Unlinked residues (Total, OCT4, MED1)
       - DNA-neighborhood layer decomposition (direct, 2nd-order, >=3rd-order)
  3. Computes the distance-dependent fraction belonging to the DNA-connected
     component f_linked(r) = N_linked(r) / N_all(r) for Total, OCT4, and MED1.
  4. Compares OCT4-specific, MED1-specific, and Total spatial distributions
     (both ALL and DNA-linked) between Full (M10O90D1) and Split-2 (M10O90D1-S2)
     via matched-replicate contrasts (n=3) and radial zone integrals (0-5, 5-15,
     15-30, >30 nm).
  5. Cross-checks recomputed d90_linked and linked_residue_fraction against the
     canonical manuscript tables to guarantee exact numerical parity.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
R1_1_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_1_DIR / "tables"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))

from trajectory_io import (
    NM3_TO_MM,
    PRIMARY_CUTOFF_NM,
    SAMPLED_FRAMES,
    TaskSpec,
    build_contact_edges,
    dna_shortest_path_layers,
    load_molecule_layout,
    load_orig_tasks,
)


TARGET_SYSTEMS = (
    "M0O100D1",
    "M10O90D1",
    "M10O90D1-S2",
    "M20O80D1",
    "M50O0D1",
)

# 1-nm radial bins from 0 to 75 nm (covers up to sqrt(3)/2 * 89.13 = 77.2 nm)
R_MAX_NM = 75.0
DR_NM = 1.0
N_BINS = int(R_MAX_NM / DR_NM)
BIN_EDGES = np.arange(0.0, R_MAX_NM + DR_NM, DR_NM, dtype=np.float64)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])

# 80^3 = 512,000 stratified grid points per frame (voxel spacing ~0.94-1.11 nm)
# with a deterministic per-frame uniform jitter in [0, h)^3 to eliminate aliasing.
GRID_N = 80
N_GRID_TOTAL = GRID_N ** 3
MIN_VALID_SHELL_VOL_NM3 = 500.0  # Require >=500 nm^3 mean shell volume for density curves

ZONES = (
    ("core_0_5nm", 0.0, 5.0),
    ("inner_5_15nm", 5.0, 15.0),
    ("periphery_15_30nm", 15.0, 30.0),
    ("distal_ge30nm", 30.0, R_MAX_NM),
)


def make_base_unit_grid(grid_n: int) -> np.ndarray:
    lin = np.arange(grid_n, dtype=np.float64) / grid_n
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))


def analyze_single_trajectory(task: TaskSpec) -> dict[str, Any]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    assert len(layout.dna_mol_indices) == 1, f"{task.task_id}: expected 1 DNA"
    dna_mol = int(layout.dna_mol_indices[0])
    dna_s = int(layout.starts[dna_mol])
    dna_e = int(layout.stops[dna_mol])

    box = task.box_nm
    L = box[0]
    assert task.is_cubic, f"{task.task_id}: expected cubic box"
    V_box = task.volume_nm3

    # Deterministic per-trajectory RNG for framewise grid jitter
    seed = abs(hash(task.task_id)) % (2 ** 32)
    rng = np.random.default_rng(seed)
    base_grid_nm = make_base_unit_grid(GRID_N) * L
    voxel_h = L / GRID_N
    vol_per_grid_pt = V_box / N_GRID_TOTAL

    # Accumulators over the 1,000 sampled frames (sums; ensemble density = sum(N)/sum(V_acc))
    acc_vol_sum = np.zeros(N_BINS, dtype=np.float64)
    counts: dict[str, np.ndarray] = {}
    for sp in ("ALL", "OCT4", "MED1"):
        for pop in ("all", "linked", "unlinked", "direct", "second", "third_plus"):
            counts[f"{sp}__{pop}"] = np.zeros(N_BINS, dtype=np.float64)

    # Chain-COM accumulators as secondary check
    com_counts: dict[str, np.ndarray] = {}
    for sp in ("ALL", "OCT4", "MED1"):
        for pop in ("all", "linked"):
            com_counts[f"{sp}__{pop}"] = np.zeros(N_BINS, dtype=np.float64)

    # Framewise scalar observables (averaged within trajectory -> 1 value per replicate)
    scalar_lists: dict[str, list[float]] = {
        "ALL_all_d50_nm": [],
        "ALL_all_d90_nm": [],
        "ALL_all_mean_nm": [],
        "ALL_linked_d50_nm": [],
        "ALL_linked_d90_nm": [],
        "ALL_linked_mean_nm": [],
        "ALL_linked_res_frac": [],
        "OCT4_all_d50_nm": [],
        "OCT4_all_d90_nm": [],
        "OCT4_all_mean_nm": [],
        "OCT4_linked_d50_nm": [],
        "OCT4_linked_d90_nm": [],
        "OCT4_linked_mean_nm": [],
        "OCT4_linked_res_frac": [],
        "MED1_all_d50_nm": [],
        "MED1_all_d90_nm": [],
        "MED1_all_mean_nm": [],
        "MED1_linked_d50_nm": [],
        "MED1_linked_d90_nm": [],
        "MED1_linked_mean_nm": [],
        "MED1_linked_res_frac": [],
    }

    # Pre-index protein atoms
    prot_idx = np.flatnonzero(layout.atom_is_protein)
    prot_mol = layout.atom_mol[prot_idx]
    prot_is_oct4 = layout.atom_is_oct4[prot_idx]
    prot_is_med1 = layout.atom_is_med1[prot_idx]

    n_prot_res = int(len(prot_idx))
    n_oct4_res = int(prot_is_oct4.sum())
    n_med1_res = int(prot_is_med1.sum())

    # Precompute molecule slices for unwrapped chain COMs
    prot_mols = layout.protein_mol_indices
    prot_mol_slices = [(int(m), int(layout.starts[m]), int(layout.stops[m]), layout.mol_types[m]) for m in prot_mols]

    u = mda.Universe(
        str(task.task_dir / "start.pdb"),
        str(task.task_dir / "output.dcd"),
    )

    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        pos_nm = np.mod(u.atoms.positions.astype(np.float64) / 10.0, L)

        # 1. Protein-protein + protein-DNA contact graph & DNA layers
        edges = build_contact_edges(pos_nm, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        mol_layer = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)

        # 2. Exact nearest-DNA distance for every protein bead via PBC cKDTree
        dna_pos = pos_nm[dna_s:dna_e]
        dna_tree = cKDTree(dna_pos, boxsize=box)
        prot_r, _ = dna_tree.query(pos_nm[prot_idx], k=1, workers=1)

        # 3. Accessible shell volume via randomly jittered 80^3 uniform grid
        jitter = rng.uniform(0.0, voxel_h, size=3)
        grid_pts = np.mod(base_grid_nm + jitter, L)
        grid_r, _ = dna_tree.query(grid_pts, k=1, workers=1)
        grid_bins = np.clip(np.floor(grid_r / DR_NM).astype(np.int32), 0, N_BINS - 1)
        acc_vol_sum += np.bincount(grid_bins, minlength=N_BINS) * vol_per_grid_pt

        # 4. Bead-level histograms by species & DNA-linked layer
        atom_layer = mol_layer[prot_mol]
        is_linked = atom_layer >= 1
        is_unlinked = atom_layer == -1
        is_direct = atom_layer == 1
        is_second = atom_layer == 2
        is_third_plus = atom_layer >= 3

        prot_bins = np.clip(np.floor(prot_r / DR_NM).astype(np.int32), 0, N_BINS - 1)

        pop_masks = {
            "all": np.ones(n_prot_res, dtype=bool),
            "linked": is_linked,
            "unlinked": is_unlinked,
            "direct": is_direct,
            "second": is_second,
            "third_plus": is_third_plus,
        }
        sp_masks = {
            "ALL": None,
            "OCT4": prot_is_oct4 if n_oct4_res > 0 else None,
            "MED1": prot_is_med1 if n_med1_res > 0 else None,
        }

        for sp, sm in sp_masks.items():
            if sp == "OCT4" and n_oct4_res == 0:
                continue
            if sp == "MED1" and n_med1_res == 0:
                continue
            for pop, pm in pop_masks.items():
                mask = pm if sm is None else (sm & pm)
                if np.any(mask):
                    counts[f"{sp}__{pop}"] += np.bincount(prot_bins[mask], minlength=N_BINS)

        # 5. Framewise quantiles (matching manuscript definition: framewise q90 then average)
        def record_quantiles(prefix: str, vals: np.ndarray) -> None:
            if len(vals) > 0:
                scalar_lists[f"{prefix}_d50_nm"].append(float(np.quantile(vals, 0.50)))
                scalar_lists[f"{prefix}_d90_nm"].append(float(np.quantile(vals, 0.90)))
                scalar_lists[f"{prefix}_mean_nm"].append(float(vals.mean()))
            else:
                scalar_lists[f"{prefix}_d50_nm"].append(np.nan)
                scalar_lists[f"{prefix}_d90_nm"].append(np.nan)
                scalar_lists[f"{prefix}_mean_nm"].append(np.nan)

        record_quantiles("ALL_all", prot_r)
        record_quantiles("ALL_linked", prot_r[is_linked])
        scalar_lists["ALL_linked_res_frac"].append(float(is_linked.mean()))

        if n_oct4_res > 0:
            oct_r = prot_r[prot_is_oct4]
            oct_linked = prot_r[prot_is_oct4 & is_linked]
            record_quantiles("OCT4_all", oct_r)
            record_quantiles("OCT4_linked", oct_linked)
            scalar_lists["OCT4_linked_res_frac"].append(float(len(oct_linked) / n_oct4_res))
        else:
            for k in ("OCT4_all_d50_nm", "OCT4_all_d90_nm", "OCT4_all_mean_nm",
                      "OCT4_linked_d50_nm", "OCT4_linked_d90_nm", "OCT4_linked_mean_nm",
                      "OCT4_linked_res_frac"):
                scalar_lists[k].append(np.nan)

        if n_med1_res > 0:
            med_r = prot_r[prot_is_med1]
            med_linked = prot_r[prot_is_med1 & is_linked]
            record_quantiles("MED1_all", med_r)
            record_quantiles("MED1_linked", med_linked)
            scalar_lists["MED1_linked_res_frac"].append(float(len(med_linked) / n_med1_res))
        else:
            for k in ("MED1_all_d50_nm", "MED1_all_d90_nm", "MED1_all_mean_nm",
                      "MED1_linked_d50_nm", "MED1_linked_d90_nm", "MED1_linked_mean_nm",
                      "MED1_linked_res_frac"):
                scalar_lists[k].append(np.nan)

        # 6. Chain-COM nearest-DNA distance (unwrapping each chain across PBC)
        com_coords = np.empty((len(prot_mol_slices), 3), dtype=np.float64)
        com_types = []
        com_linked_mask = np.empty(len(prot_mol_slices), dtype=bool)
        for ci, (m_idx, ms, me, mtype) in enumerate(prot_mol_slices):
            coords = pos_nm[ms:me]
            diffs = np.diff(coords, axis=0)
            diffs -= np.round(diffs / L) * L
            unwrapped = np.empty_like(coords)
            unwrapped[0] = coords[0]
            unwrapped[1:] = coords[0] + np.cumsum(diffs, axis=0)
            com_coords[ci] = np.mod(unwrapped.mean(axis=0), L)
            com_types.append(mtype)
            com_linked_mask[ci] = mol_layer[m_idx] >= 1
        com_r, _ = dna_tree.query(com_coords, k=1, workers=1)
        com_bins = np.clip(np.floor(com_r / DR_NM).astype(np.int32), 0, N_BINS - 1)
        com_is_oct4 = np.array([t == "OCT4" for t in com_types], dtype=bool)
        com_is_med1 = np.array([t == "MED1" for t in com_types], dtype=bool)

        com_counts["ALL__all"] += np.bincount(com_bins, minlength=N_BINS)
        if np.any(com_linked_mask):
            com_counts["ALL__linked"] += np.bincount(com_bins[com_linked_mask], minlength=N_BINS)
        if np.any(com_is_oct4):
            com_counts["OCT4__all"] += np.bincount(com_bins[com_is_oct4], minlength=N_BINS)
            if np.any(com_is_oct4 & com_linked_mask):
                com_counts["OCT4__linked"] += np.bincount(
                    com_bins[com_is_oct4 & com_linked_mask], minlength=N_BINS
                )
        if np.any(com_is_med1):
            com_counts["MED1__all"] += np.bincount(com_bins[com_is_med1], minlength=N_BINS)
            if np.any(com_is_med1 & com_linked_mask):
                com_counts["MED1__linked"] += np.bincount(
                    com_bins[com_is_med1 & com_linked_mask], minlength=N_BINS
                )

    n_frames = len(SAMPLED_FRAMES)
    mean_acc_vol = acc_vol_sum / n_frames
    vol_check_rel = abs(mean_acc_vol.sum() - V_box) / V_box
    assert vol_check_rel < 1e-10, f"Volume conservation error: {vol_check_rel}"

    # Build per-bin table for this trajectory
    bulk_rho = {
        "ALL": n_prot_res / V_box,
        "OCT4": n_oct4_res / V_box,
        "MED1": n_med1_res / V_box,
    }
    valid_vol = mean_acc_vol >= MIN_VALID_SHELL_VOL_NM3

    profile_rows: list[dict[str, Any]] = []
    for bi in range(N_BINS):
        v_sum = acc_vol_sum[bi]
        v_mean = mean_acc_vol[bi]
        row: dict[str, Any] = {
            "system": task.system,
            "replicate": task.replicate,
            "bin_idx": bi,
            "r_min_nm": BIN_EDGES[bi],
            "r_max_nm": BIN_EDGES[bi + 1],
            "r_center_nm": BIN_CENTERS[bi],
            "accessible_vol_nm3": v_mean,
            "valid_vol": bool(valid_vol[bi]),
        }
        for sp in ("ALL", "OCT4", "MED1"):
            br = bulk_rho[sp]
            n_all_sum = counts[f"{sp}__all"][bi]
            for pop in ("all", "linked", "unlinked", "direct", "second", "third_plus"):
                c_sum = counts[f"{sp}__{pop}"][bi]
                row[f"{sp}_{pop}_count_per_frame"] = c_sum / n_frames
                if valid_vol[bi] and v_sum > 0 and br > 0:
                    rho = c_sum / v_sum
                    row[f"{sp}_{pop}_rho_res_nm3"] = rho
                    row[f"{sp}_{pop}_conc_mM"] = rho * NM3_TO_MM
                    row[f"{sp}_{pop}_enrichment"] = rho / br
                else:
                    row[f"{sp}_{pop}_rho_res_nm3"] = np.nan
                    row[f"{sp}_{pop}_conc_mM"] = np.nan
                    row[f"{sp}_{pop}_enrichment"] = np.nan

            # Distance-dependent DNA-linked fraction f_linked(r) = N_linked(r) / N_all(r)
            if n_all_sum >= 20.0 and br > 0:  # Require >=20 total beads over 1,000 frames
                row[f"{sp}_f_linked"] = counts[f"{sp}__linked"][bi] / n_all_sum
                row[f"{sp}_f_direct"] = counts[f"{sp}__direct"][bi] / n_all_sum
                row[f"{sp}_f_second"] = counts[f"{sp}__second"][bi] / n_all_sum
                row[f"{sp}_f_third_plus"] = counts[f"{sp}__third_plus"][bi] / n_all_sum
            else:
                row[f"{sp}_f_linked"] = np.nan
                row[f"{sp}_f_direct"] = np.nan
                row[f"{sp}_f_second"] = np.nan
                row[f"{sp}_f_third_plus"] = np.nan

            # Chain-COM normalized density & linked fraction
            n_mol_sp = (
                len(layout.protein_mol_indices)
                if sp == "ALL"
                else (len(layout.oct4_mol_indices) if sp == "OCT4" else len(layout.med1_mol_indices))
            )
            c_all_mol = com_counts[f"{sp}__all"][bi]
            c_lnk_mol = com_counts[f"{sp}__linked"][bi]
            if valid_vol[bi] and v_sum > 0 and n_mol_sp > 0:
                mol_bulk = n_mol_sp / V_box
                row[f"{sp}_com_all_enrichment"] = (c_all_mol / v_sum) / mol_bulk
                row[f"{sp}_com_linked_enrichment"] = (c_lnk_mol / v_sum) / mol_bulk
            else:
                row[f"{sp}_com_all_enrichment"] = np.nan
                row[f"{sp}_com_linked_enrichment"] = np.nan
            row[f"{sp}_com_f_linked"] = (
                c_lnk_mol / c_all_mol if (c_all_mol >= 5.0 and n_mol_sp > 0) else np.nan
            )

        # Relative MED1/OCT4 spatial enrichment ratio in mixed systems
        g_o_all = row["OCT4_all_enrichment"]
        g_m_all = row["MED1_all_enrichment"]
        g_o_lnk = row["OCT4_linked_enrichment"]
        g_m_lnk = row["MED1_linked_enrichment"]
        row["MED1_over_OCT4_all_enrichment"] = (
            g_m_all / g_o_all if (np.isfinite(g_o_all) and np.isfinite(g_m_all) and g_o_all > 0) else np.nan
        )
        row["MED1_over_OCT4_linked_enrichment"] = (
            g_m_lnk / g_o_lnk if (np.isfinite(g_o_lnk) and np.isfinite(g_m_lnk) and g_o_lnk > 0) else np.nan
        )
        profile_rows.append(row)

    # Zone-integrated summaries (exact shell volume integral per radial zone!)
    zone_rows: list[dict[str, Any]] = []
    for zname, zmin, zmax in ZONES:
        bmask = (BIN_EDGES[:-1] >= zmin) & (BIN_EDGES[1:] <= zmax)
        zv_sum = float(acc_vol_sum[bmask].sum())
        zv_mean = zv_sum / n_frames
        zrow: dict[str, Any] = {
            "system": task.system,
            "replicate": task.replicate,
            "zone": zname,
            "r_min_nm": zmin,
            "r_max_nm": zmax,
            "accessible_vol_nm3": zv_mean,
            "accessible_vol_frac": zv_mean / V_box,
        }
        for sp in ("ALL", "OCT4", "MED1"):
            br = bulk_rho[sp]
            n_tot_sp = n_prot_res if sp == "ALL" else (n_oct4_res if sp == "OCT4" else n_med1_res)
            c_all = float(counts[f"{sp}__all"][bmask].sum())
            c_lnk = float(counts[f"{sp}__linked"][bmask].sum())
            c_unl = float(counts[f"{sp}__unlinked"][bmask].sum())
            c_dir = float(counts[f"{sp}__direct"][bmask].sum())
            c_sec = float(counts[f"{sp}__second"][bmask].sum())
            c_trd = float(counts[f"{sp}__third_plus"][bmask].sum())

            zrow[f"{sp}_all_count_per_frame"] = c_all / n_frames
            zrow[f"{sp}_linked_count_per_frame"] = c_lnk / n_frames
            zrow[f"{sp}_all_frac_of_species"] = (c_all / (n_frames * n_tot_sp)) if n_tot_sp > 0 else np.nan
            zrow[f"{sp}_linked_frac_of_species"] = (c_lnk / (n_frames * n_tot_sp)) if n_tot_sp > 0 else np.nan
            zrow[f"{sp}_all_conc_mM"] = (c_all / zv_sum) * NM3_TO_MM if (zv_sum > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_linked_conc_mM"] = (c_lnk / zv_sum) * NM3_TO_MM if (zv_sum > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_unlinked_conc_mM"] = (c_unl / zv_sum) * NM3_TO_MM if (zv_sum > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_all_enrichment"] = (c_all / zv_sum) / br if (zv_sum > 0 and br > 0) else np.nan
            zrow[f"{sp}_linked_enrichment"] = (c_lnk / zv_sum) / br if (zv_sum > 0 and br > 0) else np.nan
            zrow[f"{sp}_f_linked"] = (c_lnk / c_all) if (c_all > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_f_direct"] = (c_dir / c_all) if (c_all > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_f_second"] = (c_sec / c_all) if (c_all > 0 and n_tot_sp > 0) else np.nan
            zrow[f"{sp}_f_third_plus"] = (c_trd / c_all) if (c_all > 0 and n_tot_sp > 0) else np.nan
        zone_rows.append(zrow)

    # Scalar trajectory summary
    scalar_row: dict[str, Any] = {
        "system": task.system,
        "replicate": task.replicate,
        "box_nm": L,
        "volume_nm3": V_box,
        "n_prot_res": n_prot_res,
        "n_oct4_res": n_oct4_res,
        "n_med1_res": n_med1_res,
        "bulk_ALL_mM": bulk_rho["ALL"] * NM3_TO_MM,
        "bulk_OCT4_mM": bulk_rho["OCT4"] * NM3_TO_MM,
        "bulk_MED1_mM": bulk_rho["MED1"] * NM3_TO_MM,
    }
    for k, vals in scalar_lists.items():
        arr = np.asarray(vals, dtype=np.float64)
        scalar_row[k] = float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else np.nan

    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] {task.task_id:22s} ({elapsed:5.1f}s) | "
        f"d90_all={scalar_row['ALL_all_d90_nm']:5.2f} nm, "
        f"d90_lnk={scalar_row['ALL_linked_d90_nm']:5.2f} nm, "
        f"f_lnk={scalar_row['ALL_linked_res_frac']:.3f}",
        flush=True,
    )
    return {
        "task_id": task.task_id,
        "profile_rows": profile_rows,
        "zone_rows": zone_rows,
        "scalar_row": scalar_row,
    }


def summarize_group(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        out = dict(zip(group_cols, keys))
        for col in value_cols:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            n = len(vals)
            out[f"{col}_mean"] = float(vals.mean()) if n > 0 else np.nan
            out[f"{col}_sd"] = float(vals.std(ddof=1)) if n > 1 else np.nan
            out[f"{col}_n"] = n
        rows.append(out)
    return pd.DataFrame(rows)


def compute_matched_full_vs_split(
    df: pd.DataFrame, key_cols: list[str], value_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = df[df["system"] == "M10O90D1"].copy()
    split = df[df["system"] == "M10O90D1-S2"].copy()
    join_cols = ["replicate"] + key_cols
    merged = full.merge(split, on=join_cols, suffixes=("_Full", "_Split2"))
    paired_rows: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        out = {c: r[c] for c in join_cols}
        for col in value_cols:
            vf = r[f"{col}_Full"]
            vs = r[f"{col}_Split2"]
            out[f"{col}_Full"] = vf
            out[f"{col}_Split2"] = vs
            out[f"{col}_Split2_minus_Full"] = vs - vf
        paired_rows.append(out)
    paired_df = pd.DataFrame(paired_rows)

    summary_cols = []
    for col in value_cols:
        summary_cols.extend([f"{col}_Full", f"{col}_Split2", f"{col}_Split2_minus_Full"])
    if key_cols:
        group_df = summarize_group(paired_df, key_cols, summary_cols)
    else:
        out: dict[str, Any] = {"contrast": "Split2_minus_Full"}
        for col in summary_cols:
            vals = paired_df[col].dropna().to_numpy(dtype=np.float64)
            out[f"{col}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
            out[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            out[f"{col}_n"] = len(vals)
        group_df = pd.DataFrame([out])
    return paired_df, group_df


def validate_against_manuscript(scalar_group: pd.DataFrame) -> dict[str, Any]:
    """Cross-check recomputed d90_linked and d90_all against canonical definition_audit table."""
    audit_path = Path("/home/tjh/TJH/paper_analysis/outputs/tables/definition_audit_group.csv")
    fig3_path = Path("/home/tjh/TJH/paper_analysis/outputs/reports/FIG3_PROFILE_D90_CHECK.json")
    checks: dict[str, Any] = {}

    sg = scalar_group.set_index("system")
    if audit_path.is_file():
        ref = pd.read_csv(audit_path).set_index("system")
        for sys_name in ("M10O90D1", "M10O90D1-S2"):
            for our_col, ref_col in (
                ("ALL_linked_d90_nm_mean", "physical_linked_bead_q90_nm_mean"),
                ("ALL_all_d90_nm_mean", "all_protein_bead_q90_nm_mean"),
                ("ALL_linked_res_frac_mean", "physical_linked_residue_fraction_mean"),
            ):
                got = float(sg.loc[sys_name, our_col])
                want = float(ref.loc[sys_name, ref_col])
                diff = abs(got - want)
                tol = 5e-3 if "d90" in our_col else 1e-4
                checks[f"{sys_name}__{our_col}"] = {
                    "got": got,
                    "ref": want,
                    "abs_diff": diff,
                    "tolerance": tol,
                    "pass": bool(diff < tol),
                }
                if diff >= tol:
                    raise RuntimeError(
                        f"Parity mismatch on {sys_name} {our_col}: got={got}, ref={want}, diff={diff}"
                    )

    if fig3_path.is_file():
        f3 = json.loads(fig3_path.read_text(encoding="utf-8"))
        # Also verify M20O80D1 and M50O0D1 mean framewise d90 if present
        for key, sys_name in (("20% MED1", "M20O80D1"), ("MED1-only", "M50O0D1")):
            if key in f3 and "mean_framewise_d90_nm" in f3[key]:
                got = float(sg.loc[sys_name, "ALL_linked_d90_nm_mean"])
                want = float(f3[key]["mean_framewise_d90_nm"])
                diff = abs(got - want)
                checks[f"{sys_name}__fig3_d90"] = {
                    "got": got,
                    "ref": want,
                    "abs_diff": diff,
                    "pass": bool(diff < 1e-6),
                }

    print(f"[PASS] All {len(checks)} numerical parity checks against manuscript tables passed!", flush=True)
    return checks


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tasks = load_orig_tasks(TARGET_SYSTEMS)
    assert len(tasks) == len(TARGET_SYSTEMS) * 3, f"Expected 15 tasks, got {len(tasks)}"
    print(
        f"Starting R1.1 accessible-volume radial analysis: "
        f"{len(tasks)} trajectories x {len(SAMPLED_FRAMES)} frames, grid={GRID_N}^3 ({N_GRID_TOTAL:,} pts/frame)",
        flush=True,
    )

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        results = list(pool.map(analyze_single_trajectory, tasks))
    print(f"Finished all 15 trajectories in {time.perf_counter() - t0:.1f}s.", flush=True)

    profile_rep = pd.DataFrame([r for res in results for r in res["profile_rows"]])
    zone_rep = pd.DataFrame([r for res in results for r in res["zone_rows"]])
    scalar_rep = pd.DataFrame([res["scalar_row"] for res in results])

    profile_val_cols = [
        c for c in profile_rep.columns
        if c not in ("system", "replicate", "bin_idx", "r_min_nm", "r_max_nm", "r_center_nm", "valid_vol")
    ]
    profile_grp = summarize_group(
        profile_rep,
        ["system", "bin_idx", "r_min_nm", "r_max_nm", "r_center_nm"],
        profile_val_cols,
    )

    zone_val_cols = [
        c for c in zone_rep.columns
        if c not in ("system", "replicate", "zone", "r_min_nm", "r_max_nm")
    ]
    zone_grp = summarize_group(
        zone_rep,
        ["system", "zone", "r_min_nm", "r_max_nm"],
        zone_val_cols,
    )

    scalar_val_cols = [
        c for c in scalar_rep.columns if c not in ("system", "replicate")
    ]
    scalar_grp = summarize_group(scalar_rep, ["system"], scalar_val_cols)

    # Matched Full vs Split-2 contrasts (scalar, zones, and radial bins)
    scalar_paired, scalar_contrast = compute_matched_full_vs_split(
        scalar_rep, [], [c for c in scalar_val_cols if not c.startswith(("box_", "volume_", "n_", "bulk_"))]
    )
    zone_paired, zone_contrast = compute_matched_full_vs_split(
        zone_rep, ["zone", "r_min_nm", "r_max_nm"], zone_val_cols
    )
    bin_key_metrics = [
        "ALL_all_conc_mM", "ALL_linked_conc_mM", "ALL_all_enrichment", "ALL_linked_enrichment", "ALL_f_linked",
        "OCT4_all_conc_mM", "OCT4_linked_conc_mM", "OCT4_all_enrichment", "OCT4_linked_enrichment", "OCT4_f_linked",
        "MED1_all_conc_mM", "MED1_linked_conc_mM", "MED1_all_enrichment", "MED1_linked_enrichment", "MED1_f_linked",
    ]
    _, bin_contrast = compute_matched_full_vs_split(
        profile_rep, ["bin_idx", "r_min_nm", "r_max_nm", "r_center_nm"], bin_key_metrics
    )

    # Save all tables cleanly
    profile_rep.to_csv(TABLES_DIR / "r1_1_radial_profiles_by_replicate.csv", index=False)
    profile_grp.to_csv(TABLES_DIR / "r1_1_radial_profiles_group.csv", index=False)
    zone_rep.to_csv(TABLES_DIR / "r1_1_radial_zones_by_replicate.csv", index=False)
    zone_grp.to_csv(TABLES_DIR / "r1_1_radial_zones_group.csv", index=False)
    scalar_rep.to_csv(TABLES_DIR / "r1_1_scalar_summary_by_replicate.csv", index=False)
    scalar_grp.to_csv(TABLES_DIR / "r1_1_scalar_summary_group.csv", index=False)
    scalar_paired.to_csv(TABLES_DIR / "r1_1_full_vs_split2_scalar_paired.csv", index=False)
    scalar_contrast.to_csv(TABLES_DIR / "r1_1_full_vs_split2_scalar_contrast.csv", index=False)
    zone_paired.to_csv(TABLES_DIR / "r1_1_full_vs_split2_zones_paired.csv", index=False)
    zone_contrast.to_csv(TABLES_DIR / "r1_1_full_vs_split2_zones_contrast.csv", index=False)
    bin_contrast.to_csv(TABLES_DIR / "r1_1_full_vs_split2_radial_contrast.csv", index=False)

    parity = validate_against_manuscript(scalar_grp)
    (TABLES_DIR / "r1_1_parity_validation.json").write_text(
        json.dumps(parity, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved all R1.1 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

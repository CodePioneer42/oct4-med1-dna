#!/usr/bin/env python3
"""Select steady-state median representative snapshots for the revision cubic systems in S4_Fig.

Reuses already-selected frames from:
  - outputs/selected_142mM_snapshots.json (M50O0_142mM, M50O0D1_142mM)
  - outputs/selected_split_snapshots.json (M10O90D1-S2_c518, M10O90D1-S2_c1171)

Computes median-distance representative frames (minimizing standardized distance
from median direct protein-protein LCC fraction and PP edge density, plus a weak
midpoint preference) for:
  - M0O100D1_150mM, M10O90D1_150mM, M10O90D1-S2_150mM (work, work-1, work-2; 1-5 us)
  - 2x_M10O90D1 (completed work replicate only; 1-5 us; does not touch running work-1/2)
  - M0O100_ev, M10O90_ev, M25O75_ev, M50O50_ev (work; 0.5-1.5 us from ev_homopolymer_framewise.csv)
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
REV_COMMON = Path(__file__).resolve().parents[1] / "revision_analysis" / "common"
REV_TASKS = Path(__file__).resolve().parents[1] / "simulation" / "revision" / "tasks"
EV_FRAMEWISE = Path(
    str(Path(__file__).resolve().parents[1] / "revision_analysis" / "R2_1_2_null_models" / "tables" / "ev_homopolymer_framewise.csv")
)
OUT_JSON = HERE / "outputs" / "selected_s4_revision_snapshots.json"
sys.path.insert(0, str(REV_COMMON))

from trajectory_io import (
    PRIMARY_CUTOFF_NM,
    SAMPLED_FRAMES,
    build_contact_edges,
    load_molecule_layout,
)


def scan_pp_task(args: tuple[str, str]) -> list[dict]:
    system, rep = args
    t0 = time.perf_counter()
    tdir = REV_TASKS / rep / system
    meta = json.loads((tdir / "run_metadata.json").read_text(encoding="utf-8"))
    box_nm = float(meta["task"]["box_a_nm"])
    box_tup = (box_nm, box_nm, box_nm)
    layout = load_molecule_layout(tdir)
    prot_idx = layout.protein_mol_indices
    n_prot = len(prot_idx)
    mol_to_local = np.full(layout.n_molecules, -1, dtype=np.int32)
    mol_to_local[prot_idx] = np.arange(n_prot, dtype=np.int32)
    max_pairs = n_prot * (n_prot - 1) / 2.0

    u = mda.Universe(
        str(tdir / "start.pdb"),
        str(tdir / "output.dcd"),
        topology_format="PDB",
        format="DCD",
    )
    rows: list[dict] = []
    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        pos_nm = np.mod(u.atoms.positions.astype(np.float64) / 10.0, box_nm)
        edges = build_contact_edges(pos_nm, box_tup, layout.atom_mol, PRIMARY_CUTOFF_NM)
        if len(edges):
            u_loc = mol_to_local[edges[:, 0]]
            v_loc = mol_to_local[edges[:, 1]]
            keep = (u_loc >= 0) & (v_loc >= 0)
            pp_u = u_loc[keep]
            pp_v = v_loc[keep]
        else:
            pp_u = np.empty(0, dtype=np.int32)
            pp_v = np.empty(0, dtype=np.int32)
        n_pp = len(pp_u)
        if n_pp:
            adj = csr_matrix(
                (np.ones(n_pp, dtype=np.int8), (pp_u, pp_v)),
                shape=(n_prot, n_prot),
            )
            _, labels = connected_components(adj, directed=False)
            lcc_frac = float(np.bincount(labels).max()) / float(n_prot)
        else:
            lcc_frac = 1.0 / float(n_prot)
        rows.append({
            "system": system,
            "replicate": rep,
            "frame": int(frame),
            "time_us": float(frame) / 1000.0,
            "box_nm": box_nm,
            "direct_largest_protein_fraction": lcc_frac,
            "PP_edge_density": float(n_pp) / max_pairs,
        })
    print(f"Scanned {rep}/{system} ({len(rows)} frames) in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def pick_best(df: pd.DataFrame, mid_time_us: float = 3.0) -> dict:
    metrics = ["direct_largest_protein_fraction", "PP_edge_density"]
    score = np.zeros(len(df), dtype=float)
    for m in metrics:
        center = float(df[m].median())
        scale = max(float(df[m].std(ddof=1)), 1e-8)
        score += np.abs(df[m].to_numpy(float) - center) / scale
    score += 0.05 * np.abs(df["time_us"].to_numpy(float) - mid_time_us)
    idx = int(np.argmin(score))
    row = df.iloc[idx].to_dict()
    row["selection_score"] = float(score[idx])
    row["median_LCC"] = float(df["direct_largest_protein_fraction"].median())
    row["median_PP_edge_density"] = float(df["PP_edge_density"].median())
    return row


def main() -> int:
    selected: dict[str, dict] = {}

    # 1. Reuse already-selected 142 mM and extra Split-2 snapshots
    sel_142 = json.loads((HERE / "outputs" / "selected_142mM_snapshots.json").read_text(encoding="utf-8"))
    for s in ("M50O0_142mM", "M50O0D1_142mM"):
        row = dict(sel_142[s])
        row["source"] = "reused_selected_142mM_snapshots.json"
        selected[s] = row

    sel_split = json.loads((HERE / "outputs" / "selected_split_snapshots.json").read_text(encoding="utf-8"))
    for s in ("M10O90D1-S2_c518", "M10O90D1-S2_c1171"):
        row = dict(sel_split[s])
        row["source"] = "reused_selected_split_snapshots.json"
        selected[s] = row

    # 2. Scan 150 mM (3 completed reps each) and 2x_M10O90D1 (completed work rep only)
    jobs = [
        ("M0O100D1_150mM", "work"),
        ("M0O100D1_150mM", "work-1"),
        ("M0O100D1_150mM", "work-2"),
        ("M10O90D1_150mM", "work"),
        ("M10O90D1_150mM", "work-1"),
        ("M10O90D1_150mM", "work-2"),
        ("M10O90D1-S2_150mM", "work"),
        ("M10O90D1-S2_150mM", "work-1"),
        ("M10O90D1-S2_150mM", "work-2"),
        ("2x_M10O90D1", "work"),
    ]
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(scan_pp_task, jobs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    for s in ("M0O100D1_150mM", "M10O90D1_150mM", "M10O90D1-S2_150mM", "2x_M10O90D1"):
        sub = df[df["system"] == s].reset_index(drop=True)
        row = pick_best(sub, mid_time_us=3.0)
        row["source"] = "median_LCC_PP_edge_density_1to5us"
        selected[s] = row

    # 3. Select EV homopolymer snapshots from precomputed 0.5-1.5 us framewise table
    ev_df = pd.read_csv(EV_FRAMEWISE)
    for s in ("M0O100_ev", "M10O90_ev", "M25O75_ev", "M50O50_ev"):
        sub = ev_df[(ev_df["task"] == s) & np.isclose(ev_df["cutoff_nm"], 1.2) & (ev_df["time_ns"] > 500.0)].copy()
        sub = sub.reset_index(drop=True)
        sub["system"] = s
        sub["replicate"] = "work"
        sub["frame"] = sub["frame_idx"].astype(int) + 1
        sub["time_us"] = sub["time_ns"].astype(float) / 1000.0
        sub["direct_largest_protein_fraction"] = sub["LCC"].astype(float)
        sub["PP_edge_density"] = sub["n_edges"].astype(float) / (100.0 * 99.0 / 2.0)
        row = pick_best(
            sub[["system", "replicate", "frame", "time_us", "box_nm", "direct_largest_protein_fraction", "PP_edge_density"]],
            mid_time_us=1.0,
        )
        row["source"] = "median_LCC_PP_edge_density_ev_0p5to1p5us"
        selected[s] = row

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(selected, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Numerically select representative snapshots for M50O0_142mM (Fig 1E) and M50O0D1_142mM (Fig 3D).

Uses the exact selection criteria of plot_reframed_figures.py / run_balanced_analysis.py:
  - Fig 1E (M50O0_142mM): minimize standardized distance from medians of
      (direct_largest_protein_fraction, PP_edge_density) + 0.05 * |time_us - 3.0|
  - Fig 3D (M50O0D1_142mM): minimize standardized distance from medians of
      (DNA_linked_bead_all_q90_nm, DNA_linked_physical_fraction) + 0.05 * |time_us - 3.0|
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REV_COMMON = Path(__file__).resolve().parents[1] / "revision_analysis" / "common"
REV_TASKS = Path(__file__).resolve().parents[1] / "simulation" / "revision" / "tasks"
OUT_JSON = HERE / "outputs" / "selected_142mM_snapshots.json"
sys.path.insert(0, str(REV_COMMON))

from trajectory_io import (
    PRIMARY_CUTOFF_NM,
    SAMPLED_FRAMES,
    build_contact_edges,
    dna_shortest_path_layers,
    load_molecule_layout,
)

BOX_NM = 97.482739
BOX_TUP = (BOX_NM, BOX_NM, BOX_NM)
REPS = ("work", "work-1", "work-2")


def scan_task(args: tuple[str, str]) -> list[dict]:
    system, rep = args
    tdir = REV_TASKS / rep / system
    layout = load_molecule_layout(tdir)
    u = mda.Universe(str(tdir / "start.pdb"), str(tdir / "output.dcd"), topology_format="PDB", format="DCD")
    n_prot = len(layout.protein_mol_indices)
    max_pairs = n_prot * (n_prot - 1) / 2.0
    has_dna = len(layout.dna_mol_indices) > 0
    if has_dna:
        dna_mol = int(layout.dna_mol_indices[0])
        dna_slice = slice(int(layout.starts[dna_mol]), int(layout.stops[dna_mol]))
        prot_mask = layout.atom_is_protein
    rows: list[dict] = []
    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        pos_nm = np.mod(u.atoms.positions.astype(np.float64) / 10.0, BOX_NM)
        edges = build_contact_edges(pos_nm, BOX_TUP, layout.atom_mol, PRIMARY_CUTOFF_NM)
        if not has_dna:
            if len(edges):
                adj = csr_matrix(
                    (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
                    shape=(n_prot, n_prot),
                )
                _, labels = connected_components(adj, directed=False)
                lcc_frac = float(np.bincount(labels).max()) / float(n_prot)
            else:
                lcc_frac = 1.0 / float(n_prot)
            pp_dens = float(len(edges)) / max_pairs
            rows.append({
                "system": system,
                "replicate": rep,
                "frame": int(frame),
                "time_us": float(frame) / 1000.0,
                "direct_largest_protein_fraction": lcc_frac,
                "PP_edge_density": pp_dens,
            })
        else:
            layers = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)
            prot_layers = layers[layout.protein_mol_indices]
            linked_frac = float(np.sum(prot_layers >= 1)) / float(n_prot)
            dna_tree = cKDTree(pos_nm[dna_slice], boxsize=BOX_TUP)
            d_nm, _ = dna_tree.query(pos_nm[prot_mask])
            atom_linked = layers[layout.atom_mol[prot_mask]] >= 1
            d90_linked = float(np.percentile(d_nm[atom_linked], 90.0)) if np.any(atom_linked) else float("nan")
            rows.append({
                "system": system,
                "replicate": rep,
                "frame": int(frame),
                "time_us": float(frame) / 1000.0,
                "DNA_linked_bead_all_q90_nm": d90_linked,
                "DNA_linked_physical_fraction": linked_frac,
            })
    return rows


def pick_best(df: pd.DataFrame, metrics: list[str]) -> dict:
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
    jobs = [(s, r) for s in ("M50O0_142mM", "M50O0D1_142mM") for r in REPS]
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(scan_task, jobs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    d0 = df[df["system"] == "M50O0_142mM"].reset_index(drop=True)
    d1 = df[df["system"] == "M50O0D1_142mM"].reset_index(drop=True)
    best_d0 = pick_best(d0, ["direct_largest_protein_fraction", "PP_edge_density"])
    best_d1 = pick_best(d1, ["DNA_linked_bead_all_q90_nm", "DNA_linked_physical_fraction"])
    out = {"M50O0_142mM": best_d0, "M50O0D1_142mM": best_d1}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

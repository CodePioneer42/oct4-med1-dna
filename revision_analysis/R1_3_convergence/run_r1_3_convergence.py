#!/usr/bin/env python3
"""R1.3 Analysis: Convergence (0-5 us traces & 1-us blocks), protein exchange, and Full-vs-Split cutoff sensitivity.

Directly addresses Reviewer 1 Comment 1.3:
  1. Full 0-5 us time traces (1,250 frames: 1, 5, ..., 4997 at 4-ns stride, containing
     the exact 1,000 canonical production frames 1001..4997) and 1-us block averages
     (0-1, 1-2, 2-3, 3-4, 4-5 us) for:
       - Direct-protein LCC fraction (5 -DNA & 5 +DNA systems, n=3 each)
       - Direct DNA-contacting fraction, total DNA-linked fraction, and d90_linked
         (all 5 +DNA systems, n=3 each)
  2. Protein exchange diagnostics over 1-5 us (4-ns canonical resolution + 20-ns
     flicker-filtered cross-check) into and out of BOTH:
       - the DNA-connected component (layer >= 1)
       - direct DNA contact (layer == 1)
     separately for OCT4 and MED1: entry/exit transitions per chain, visited-both /
     always-in / never-in fractions, autocorrelation C(dt), and survival S(dt).
  3. Contact-cutoff sensitivity (1.0, 1.2, 1.4 nm) for principal Full vs. Split-2
     results (M10O90D1 vs M10O90D1-S2, matched n=3): direct LCC, DNA neighborhood
     layer chain counts (direct, 2nd-order, >=3rd-order), DNA-linked residue fraction,
     and d90_linked (All, OCT4, MED1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Any

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
R1_3_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_3_DIR / "tables"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))

from trajectory_io import (
    PRIMARY_CUTOFF_NM,
    TaskSpec,
    build_contact_edges,
    dna_shortest_path_layers,
    load_molecule_layout,
    load_orig_tasks,
)


MINUS_DNA_SYSTEMS = ("M0O100", "M10O90", "M20O80", "M50O50", "M50O0")
PLUS_DNA_SYSTEMS = ("M0O100D1", "M10O90D1", "M10O90D1-S2", "M20O80D1", "M50O0D1")
ALL_SYSTEMS = MINUS_DNA_SYSTEMS + PLUS_DNA_SYSTEMS
CUTOFF_SENS_SYSTEMS = {"M10O90D1", "M10O90D1-S2"}
CUTOFFS = (1.0, 1.2, 1.4)

# 1,250 frames from 1 ns to 4,997 ns (4-ns spacing):
#   frames 1..997    (250 frames) -> 0-1 us equilibration window
#   frames 1001..4997 (1000 frames) -> exact canonical 1-5 us production window
FULL_FRAMES = tuple(range(1, 5001, 4))
PROD_MASK = np.array([f >= 1001 for f in FULL_FRAMES], dtype=bool)
LAGS_FRAMES = (1, 2, 3, 5, 10, 25, 50, 125, 250)  # 4, 8, 12, 20, 40, 100, 200, 500, 1000 ns


def direct_protein_lcc_fraction(n_prot: int, edges: np.ndarray) -> float:
    if n_prot <= 0:
        return np.nan
    adj: list[list[int]] = [[] for _ in range(n_prot)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui < n_prot and vi < n_prot:
            adj[ui].append(vi)
            adj[vi].append(ui)
    visited = [False] * n_prot
    best = 0
    for i in range(n_prot):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            size = 0
            while stack:
                cur = stack.pop()
                size += 1
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            if size > best:
                best = size
    return best / n_prot


def build_multicutoff_edges(
    wrapped_pos_nm: np.ndarray,
    box_nm: tuple[float, float, float],
    atom_mol: np.ndarray,
    cutoffs: tuple[float, ...] = CUTOFFS,
) -> dict[float, np.ndarray]:
    max_r = max(cutoffs)
    tree = cKDTree(wrapped_pos_nm, boxsize=box_nm)
    pairs = tree.query_pairs(r=max_r, output_type="ndarray")
    if len(pairs) == 0:
        return {c: np.empty((0, 2), dtype=np.int32) for c in cutoffs}
    m1 = atom_mol[pairs[:, 0]]
    m2 = atom_mol[pairs[:, 1]]
    inter = m1 != m2
    if not np.any(inter):
        return {c: np.empty((0, 2), dtype=np.int32) for c in cutoffs}
    p_inter = pairs[inter]
    u_all = np.minimum(m1[inter], m2[inter]).astype(np.int64)
    v_all = np.maximum(m1[inter], m2[inter]).astype(np.int64)

    # Exact minimum-image Euclidean distance for intermolecular pairs <= max_r
    box_arr = np.asarray(box_nm, dtype=np.float64)
    diff = wrapped_pos_nm[p_inter[:, 0]] - wrapped_pos_nm[p_inter[:, 1]]
    diff -= np.round(diff / box_arr) * box_arr
    dist = np.linalg.norm(diff, axis=1)

    out: dict[float, np.ndarray] = {}
    for c in cutoffs:
        cmask = dist <= c
        if not np.any(cmask):
            out[c] = np.empty((0, 2), dtype=np.int32)
            continue
        keys = (u_all[cmask] << 32) | v_all[cmask]
        uniq = np.unique(keys)
        arr = np.empty((len(uniq), 2), dtype=np.int32)
        arr[:, 0] = (uniq >> 32).astype(np.int32)
        arr[:, 1] = (uniq & 0xFFFFFFFF).astype(np.int32)
        out[c] = arr
    return out


def compute_exchange_stats(
    mat: np.ndarray,
    system: str,
    replicate: str,
    species: str,
    state_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute exchange metrics on binary state matrix mat (n_frames x n_chains) over 1-5 us."""
    n_t, n_c = mat.shape
    assert n_t == 1000
    # At canonical 4-ns resolution
    transitions = np.abs(np.diff(mat.astype(np.int8), axis=0)).sum(axis=0)  # per chain
    entries = ((~mat[:-1]) & mat[1:]).sum(axis=0)
    exits = (mat[:-1] & (~mat[1:])).sum(axis=0)

    # Downsampled 20-ns stride (every 5th frame = 200 frames) to filter single-frame flicker
    mat20 = mat[::5]
    transitions_20ns = np.abs(np.diff(mat20.astype(np.int8), axis=0)).sum(axis=0)

    occ = mat.mean(axis=0)  # fraction of frames in state per chain
    always_in = float(np.mean(occ == 1.0))
    never_in = float(np.mean(occ == 0.0))
    visited_both = float(np.mean((occ > 0.0) & (occ < 1.0)))

    # Mean dwell time in-state (counting completed + edge runs in ns, 4 ns per frame)
    run_lengths_in: list[int] = []
    for ci in range(n_c):
        col = mat[:, ci]
        if not np.any(col):
            continue
        padded = np.concatenate(([False], col, [False]))
        d = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        run_lengths_in.extend((ends - starts).tolist())
    mean_dwell_ns = float(np.mean(run_lengths_in) * 4.0) if run_lengths_in else 0.0
    median_dwell_ns = float(np.median(run_lengths_in) * 4.0) if run_lengths_in else 0.0

    summary = {
        "system": system,
        "replicate": replicate,
        "species": species,
        "state": state_name,
        "n_chains": n_c,
        "mean_occupancy": float(occ.mean()),
        "mean_transitions_4ns": float(transitions.mean()),
        "mean_entries_4ns": float(entries.mean()),
        "mean_exits_4ns": float(exits.mean()),
        "mean_transitions_20ns": float(transitions_20ns.mean()),
        "frac_visited_both": visited_both,
        "frac_always_in": always_in,
        "frac_never_in": never_in,
        "mean_dwell_ns": mean_dwell_ns,
        "median_dwell_ns": median_dwell_ns,
    }

    # Autocorrelation C(dt) and conditional persistence P(s(t+dt)=1 | s(t)=1)
    acf_rows: list[dict[str, Any]] = []
    x = mat.astype(np.float64)
    p_bar = float(x.mean())
    var = p_bar * (1.0 - p_bar)
    for lag in LAGS_FRAMES:
        a = x[:-lag]
        b = x[lag:]
        joint = float(np.mean(a * b))
        cond_persist = float(joint / np.mean(a)) if np.mean(a) > 0 else np.nan
        # Normalized fluctuation autocorrelation C(dt) = (<s(t)s(t+dt)> - <s^2_mean>) / var
        acf = float((joint - p_bar * p_bar) / var) if var > 1e-12 else np.nan
        acf_rows.append(
            {
                "system": system,
                "replicate": replicate,
                "species": species,
                "state": state_name,
                "lag_ns": lag * 4,
                "autocorr": acf,
                "cond_persist": cond_persist,
            }
        )
    return summary, acf_rows


def analyze_trajectory(task: TaskSpec) -> dict[str, Any]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    has_dna = len(layout.dna_mol_indices) == 1
    dna_mol = int(layout.dna_mol_indices[0]) if has_dna else -1
    n_prot = len(layout.protein_mol_indices)
    prot_idx = np.flatnonzero(layout.atom_is_protein)
    prot_mol = layout.atom_mol[prot_idx]
    prot_is_oct4 = layout.atom_is_oct4[prot_idx]
    prot_is_med1 = layout.atom_is_med1[prot_idx]
    n_oct4_res = int(prot_is_oct4.sum())
    n_med1_res = int(prot_is_med1.sum())

    L = task.box_nm[0]
    box = task.box_nm
    do_multicut = task.system in CUTOFF_SENS_SYSTEMS

    if has_dna:
        dna_s = int(layout.starts[dna_mol])
        dna_e = int(layout.stops[dna_mol])
        linked_mat = np.zeros((1000, n_prot), dtype=bool)
        direct_mat = np.zeros((1000, n_prot), dtype=bool)
    else:
        dna_s = dna_e = 0
        linked_mat = direct_mat = None

    trace_rows: list[dict[str, Any]] = []
    cutoff_accum: dict[float, dict[str, list[float]]] = {
        c: {
            "direct_LCC_frac": [],
            "direct_DNA_chains": [],
            "second_order_chains": [],
            "third_plus_chains": [],
            "DNA_linked_chains": [],
            "DNA_linked_chain_frac": [],
            "ALL_linked_res_frac": [],
            "ALL_linked_d90_nm": [],
            "OCT4_linked_d90_nm": [],
            "MED1_linked_d90_nm": [],
        }
        for c in CUTOFFS
    }

    u = mda.Universe(
        str(task.task_dir / "start.pdb"),
        str(task.task_dir / "output.dcd"),
    )

    prod_i = 0
    for frame in FULL_FRAMES:
        u.trajectory[frame - 1]
        pos_nm = np.mod(u.atoms.positions.astype(np.float64) / 10.0, L)
        is_prod = frame >= 1001

        if do_multicut and is_prod:
            edges_by_c = build_multicutoff_edges(pos_nm, box, layout.atom_mol, CUTOFFS)
            edges_12 = edges_by_c[PRIMARY_CUTOFF_NM]
        else:
            edges_12 = build_contact_edges(pos_nm, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
            edges_by_c = None

        lcc_12 = direct_protein_lcc_fraction(n_prot, edges_12)
        block_idx = (frame - 1) // 1000  # 0:0-1us, 1:1-2us, 2:2-3us, 3:3-4us, 4:4-5us

        row: dict[str, Any] = {
            "system": task.system,
            "replicate": task.replicate,
            "frame": frame,
            "time_us": frame / 1000.0,
            "block": f"{block_idx}-{block_idx+1}us",
            "block_idx": block_idx,
            "direct_LCC_frac": lcc_12,
        }

        if has_dna:
            layers_12 = dna_shortest_path_layers(layout.n_molecules, edges_12, dna_mol)[:n_prot]
            dir_mask = layers_12 == 1
            sec_mask = layers_12 == 2
            trd_mask = layers_12 >= 3
            lnk_mask = layers_12 >= 1

            dna_tree = cKDTree(pos_nm[dna_s:dna_e], boxsize=box)
            prot_r, _ = dna_tree.query(pos_nm[prot_idx], k=1, workers=1)
            atom_lnk = lnk_mask[prot_mol]

            d90_all = float(np.quantile(prot_r[atom_lnk], 0.90)) if np.any(atom_lnk) else np.nan
            d90_oct = (
                float(np.quantile(prot_r[atom_lnk & prot_is_oct4], 0.90))
                if (n_oct4_res > 0 and np.any(atom_lnk & prot_is_oct4))
                else np.nan
            )
            d90_med = (
                float(np.quantile(prot_r[atom_lnk & prot_is_med1], 0.90))
                if (n_med1_res > 0 and np.any(atom_lnk & prot_is_med1))
                else np.nan
            )

            row.update(
                {
                    "direct_DNA_frac": float(dir_mask.mean()),
                    "second_order_frac": float(sec_mask.mean()),
                    "third_plus_frac": float(trd_mask.mean()),
                    "DNA_linked_frac": float(lnk_mask.mean()),
                    "ALL_linked_res_frac": float(atom_lnk.mean()),
                    "ALL_linked_d90_nm": d90_all,
                    "OCT4_linked_d90_nm": d90_oct,
                    "MED1_linked_d90_nm": d90_med,
                }
            )

            if is_prod:
                assert linked_mat is not None and direct_mat is not None
                linked_mat[prod_i] = lnk_mask
                direct_mat[prod_i] = dir_mask
                prod_i += 1

            if do_multicut and is_prod and edges_by_c is not None:
                for c in CUTOFFS:
                    ec = edges_by_c[c]
                    lcc_c = direct_protein_lcc_fraction(n_prot, ec)
                    lc = dna_shortest_path_layers(layout.n_molecules, ec, dna_mol)[:n_prot]
                    d_c = lc == 1
                    s_c = lc == 2
                    t_c = lc >= 3
                    l_c = lc >= 1
                    al_c = l_c[prot_mol]
                    acc = cutoff_accum[c]
                    acc["direct_LCC_frac"].append(lcc_c)
                    acc["direct_DNA_chains"].append(float(d_c.sum()))
                    acc["second_order_chains"].append(float(s_c.sum()))
                    acc["third_plus_chains"].append(float(t_c.sum()))
                    acc["DNA_linked_chains"].append(float(l_c.sum()))
                    acc["DNA_linked_chain_frac"].append(float(l_c.mean()))
                    acc["ALL_linked_res_frac"].append(float(al_c.mean()))
                    acc["ALL_linked_d90_nm"].append(
                        float(np.quantile(prot_r[al_c], 0.90)) if np.any(al_c) else np.nan
                    )
                    acc["OCT4_linked_d90_nm"].append(
                        float(np.quantile(prot_r[al_c & prot_is_oct4], 0.90))
                        if np.any(al_c & prot_is_oct4)
                        else np.nan
                    )
                    acc["MED1_linked_d90_nm"].append(
                        float(np.quantile(prot_r[al_c & prot_is_med1], 0.90))
                        if np.any(al_c & prot_is_med1)
                        else np.nan
                    )
        else:
            row.update(
                {
                    "direct_DNA_frac": np.nan,
                    "second_order_frac": np.nan,
                    "third_plus_frac": np.nan,
                    "DNA_linked_frac": np.nan,
                    "ALL_linked_res_frac": np.nan,
                    "ALL_linked_d90_nm": np.nan,
                    "OCT4_linked_d90_nm": np.nan,
                    "MED1_linked_d90_nm": np.nan,
                }
            )
        trace_rows.append(row)

    # Compute protein exchange diagnostics for +DNA systems
    exchange_rows: list[dict[str, Any]] = []
    acf_rows: list[dict[str, Any]] = []
    if has_dna:
        assert prod_i == 1000 and linked_mat is not None and direct_mat is not None
        mol_types_prot = np.array([layout.mol_types[m] for m in layout.protein_mol_indices])
        for sp_name, mask in (
            ("ALL", np.ones(n_prot, dtype=bool)),
            ("OCT4", mol_types_prot == "OCT4"),
            ("MED1", mol_types_prot == "MED1"),
        ):
            if not np.any(mask):
                continue
            for st_name, mat_full in (("DNA_linked", linked_mat), ("direct_DNA", direct_mat)):
                s_row, a_rows = compute_exchange_stats(
                    mat_full[:, mask], task.system, task.replicate, sp_name, st_name
                )
                exchange_rows.append(s_row)
                acf_rows.extend(a_rows)

    # Summarize cutoff sensitivity for this trajectory
    cutoff_rows: list[dict[str, Any]] = []
    if do_multicut:
        for c in CUTOFFS:
            crow: dict[str, Any] = {
                "system": task.system,
                "replicate": task.replicate,
                "cutoff_nm": c,
            }
            for k, vals in cutoff_accum[c].items():
                crow[k] = float(np.nanmean(vals))
            cutoff_rows.append(crow)

    elapsed = time.perf_counter() - t0
    print(f"[DONE] {task.task_id:22s} ({elapsed:5.1f}s)", flush=True)
    return {
        "trace_rows": trace_rows,
        "exchange_rows": exchange_rows,
        "acf_rows": acf_rows,
        "cutoff_rows": cutoff_rows,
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


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tasks = load_orig_tasks(ALL_SYSTEMS)
    assert len(tasks) == len(ALL_SYSTEMS) * 3, f"Expected 30 tasks, got {len(tasks)}"
    print(
        f"Starting R1.3 analysis: {len(tasks)} trajectories x {len(FULL_FRAMES)} frames (0-5 us).",
        flush=True,
    )
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=18) as pool:
        results = list(pool.map(analyze_trajectory, tasks))
    print(f"Finished all {len(tasks)} trajectories in {time.perf_counter() - t0:.1f}s.", flush=True)

    trace_df = pd.DataFrame([r for res in results for r in res["trace_rows"]])
    exchange_rep = pd.DataFrame([r for res in results for r in res["exchange_rows"]])
    acf_rep = pd.DataFrame([r for res in results for r in res["acf_rows"]])
    cutoff_rep = pd.DataFrame([r for res in results for r in res["cutoff_rows"]])

    obs_cols = [
        "direct_LCC_frac",
        "direct_DNA_frac",
        "second_order_frac",
        "third_plus_frac",
        "DNA_linked_frac",
        "ALL_linked_res_frac",
        "ALL_linked_d90_nm",
        "OCT4_linked_d90_nm",
        "MED1_linked_d90_nm",
    ]

    # 1. Smoothed 100-ns window traces (50 bins across 0-5 us) + full framewise traces
    trace_df["window_100ns"] = ((trace_df["frame"] - 1) // 100) * 0.1 + 0.05
    trace_100ns_rep = (
        trace_df.groupby(["system", "replicate", "window_100ns"], as_index=False)[obs_cols].mean()
    )
    trace_100ns_grp = summarize_group(trace_100ns_rep, ["system", "window_100ns"], obs_cols)

    # 2. 1-us block averages (0-1, 1-2, 2-3, 3-4, 4-5 us)
    block_rep = (
        trace_df.groupby(["system", "replicate", "block_idx", "block"], as_index=False)[obs_cols].mean()
    )
    block_grp = summarize_group(block_rep, ["system", "block_idx", "block"], obs_cols)

    # 3. Protein exchange summaries
    ex_cols = [
        "mean_occupancy",
        "mean_transitions_4ns",
        "mean_entries_4ns",
        "mean_exits_4ns",
        "mean_transitions_20ns",
        "frac_visited_both",
        "frac_always_in",
        "frac_never_in",
        "mean_dwell_ns",
        "median_dwell_ns",
    ]
    exchange_grp = summarize_group(exchange_rep, ["system", "species", "state"], ex_cols)
    acf_grp = summarize_group(acf_rep, ["system", "species", "state", "lag_ns"], ["autocorr", "cond_persist"])

    # 4. Cutoff sensitivity group + matched Split-2 - Full contrast
    cut_cols = [c for c in cutoff_rep.columns if c not in ("system", "replicate", "cutoff_nm")]
    cutoff_grp = summarize_group(cutoff_rep, ["system", "cutoff_nm"], cut_cols)

    full_c = cutoff_rep[cutoff_rep["system"] == "M10O90D1"]
    split_c = cutoff_rep[cutoff_rep["system"] == "M10O90D1-S2"]
    merged_c = full_c.merge(split_c, on=["replicate", "cutoff_nm"], suffixes=("_Full", "_Split2"))
    for col in cut_cols:
        merged_c[f"{col}_Split2_minus_Full"] = merged_c[f"{col}_Split2"] - merged_c[f"{col}_Full"]
        merged_c[f"{col}_pct_change"] = (
            100.0 * merged_c[f"{col}_Split2_minus_Full"] / merged_c[f"{col}_Full"]
        )
    contrast_cols = [
        c for c in merged_c.columns if c not in ("system_Full", "system_Split2", "replicate", "cutoff_nm")
    ]
    cutoff_contrast = summarize_group(merged_c, ["cutoff_nm"], contrast_cols)

    # Save tables
    trace_100ns_rep.to_csv(TABLES_DIR / "r1_3_traces_100ns_by_replicate.csv", index=False)
    trace_100ns_grp.to_csv(TABLES_DIR / "r1_3_traces_100ns_group.csv", index=False)
    block_rep.to_csv(TABLES_DIR / "r1_3_blocks_1us_by_replicate.csv", index=False)
    block_grp.to_csv(TABLES_DIR / "r1_3_blocks_1us_group.csv", index=False)
    exchange_rep.to_csv(TABLES_DIR / "r1_3_exchange_by_replicate.csv", index=False)
    exchange_grp.to_csv(TABLES_DIR / "r1_3_exchange_group.csv", index=False)
    acf_grp.to_csv(TABLES_DIR / "r1_3_exchange_acf_group.csv", index=False)
    cutoff_rep.to_csv(TABLES_DIR / "r1_3_cutoff_sensitivity_by_replicate.csv", index=False)
    cutoff_grp.to_csv(TABLES_DIR / "r1_3_cutoff_sensitivity_group.csv", index=False)
    cutoff_contrast.to_csv(TABLES_DIR / "r1_3_cutoff_sensitivity_contrast.csv", index=False)

    print(f"Saved all R1.3 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""R1.5 Analysis: Physiological 150 mM vs. 82 mM monovalent-salt triad (n = 3).

Compares matched OCT4-only + DNA, 10% MED1 + DNA (Full), and 10% MED1 + DNA (Split-2)
between 82 mM (original balanced design) and 150 mM (new revision simulations) across
1,000 production frames (1.001-4.997 us, 4 ns stride) plus 0-5 us 1-us convergence blocks.

Outputs under revision_analysis/R1_5_salt_sensitivity/tables/:
  - r1_5_scalar_summary_by_replicate.csv / _group.csv
  - r1_5_split_contrasts_by_salt.csv        (matched Split-2 vs Full at 82 mM and 150 mM)
  - r1_5_radial_profiles_by_replicate.csv / _group.csv
  - r1_5_radial_zones_by_replicate.csv / _group.csv
  - r1_5_blocks_1us_by_replicate.csv / _group.csv
  - r1_5_exchange_by_replicate.csv / _group.csv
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
R15_DIR = Path(__file__).resolve().parent
TABLES_DIR = R15_DIR / "tables"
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
    load_rev_tasks,
)

ORIG_SYSTEMS = ("M0O100D1", "M10O90D1", "M10O90D1-S2")
REV_SYSTEMS = ("M0O100D1_150mM", "M10O90D1_150mM", "M10O90D1-S2_150mM")
BASE_MAP = {
    "M0O100D1": "M0O100D1",
    "M10O90D1": "M10O90D1",
    "M10O90D1-S2": "M10O90D1-S2",
    "M0O100D1_150mM": "M0O100D1",
    "M10O90D1_150mM": "M10O90D1",
    "M10O90D1-S2_150mM": "M10O90D1-S2",
}

RADIAL_MAX_NM = 40.0
RADIAL_BIN_NM = 1.0
N_BINS = int(round(RADIAL_MAX_NM / RADIAL_BIN_NM))
BIN_EDGES = np.linspace(0.0, RADIAL_MAX_NM, N_BINS + 1)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
GRID_N = 80  # 512,000 jittered volume probes per frame (identical to R1.1)

ZONES: tuple[tuple[str, float, float], ...] = (
    ("core_0_5", 0.0, 5.0),
    ("inner_5_15", 5.0, 15.0),
    ("periph_15_30", 15.0, 30.0),
    ("distal_gt30", 30.0, 1e6),
)

ALL_FRAMES_5US = tuple(range(1, 5001, 4))  # 1,250 frames: 0-5 us at 4-ns stride


def direct_protein_graph_stats(
    n_prot: int,
    protein_mol_indices: np.ndarray,
    med1_set: set[int],
    oct4_set: set[int],
    edges: np.ndarray,
) -> tuple[float, float, float, float]:
    """Direct protein-protein LCC fraction, free-chain fraction, deg_OCT4, deg_MED1 (DNA excluded)."""
    idx_map = {int(m): i for i, m in enumerate(protein_mol_indices)}
    adj: list[list[int]] = [[] for _ in range(n_prot)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui in idx_map and vi in idx_map:
            a, b = idx_map[ui], idx_map[vi]
            adj[a].append(b)
            adj[b].append(a)
    vis = [False] * n_prot
    best = 0
    free = 0
    deg_o: list[int] = []
    deg_m: list[int] = []
    for i, orig_m in enumerate(protein_mol_indices):
        d = len(adj[i])
        if d == 0:
            free += 1
        if int(orig_m) in oct4_set:
            deg_o.append(d)
        elif int(orig_m) in med1_set:
            deg_m.append(d)
        if not vis[i]:
            st = [i]
            vis[i] = True
            sz = 0
            while st:
                cur = st.pop()
                sz += 1
                for nxt in adj[cur]:
                    if not vis[nxt]:
                        vis[nxt] = True
                        st.append(nxt)
            if sz > best:
                best = sz
    return (
        best / n_prot,
        free / n_prot,
        float(np.mean(deg_o)) if deg_o else np.nan,
        float(np.mean(deg_m)) if deg_m else np.nan,
    )


def oct4_bridging_frame_stats(
    med1_mols: np.ndarray,
    oct4_mols: np.ndarray,
    edges: np.ndarray,
) -> dict[str, float]:
    """Direct OCT4-only component bridging metrics per frame (identical to R1.4)."""
    if len(med1_mols) == 0 or len(oct4_mols) == 0:
        return {
            "dist_oct4_comp_ge1": np.nan,
            "dist_oct4_comp_ge2": np.nan,
            "frac_med1_bridge_ge1": np.nan,
            "frac_med1_bridge_ge2": np.nan,
            "bridged_pairs_per_med1": np.nan,
            "sys_cross_cluster_pairs": np.nan,
            "sys_same_cluster_pairs": np.nan,
            "sys_cross_cluster_share": np.nan,
        }

    oct4_idx = {int(m): i for i, m in enumerate(oct4_mols)}
    med1_idx = {int(m): i for i, m in enumerate(med1_mols)}
    n_o = len(oct4_mols)
    n_m = len(med1_mols)

    adj_o: list[list[int]] = [[] for _ in range(n_o)]
    m_to_o: list[set[int]] = [set() for _ in range(n_m)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        uo, vo = ui in oct4_idx, vi in oct4_idx
        if uo and vo:
            a, b = oct4_idx[ui], oct4_idx[vi]
            adj_o[a].append(b)
            adj_o[b].append(a)
        elif uo and (vi in med1_idx):
            m_to_o[med1_idx[vi]].add(oct4_idx[ui])
        elif vo and (ui in med1_idx):
            m_to_o[med1_idx[ui]].add(oct4_idx[vi])

    comp_id = np.full(n_o, -1, dtype=np.int32)
    comp_sizes: list[int] = []
    cid = 0
    for i in range(n_o):
        if comp_id[i] == -1:
            st = [i]
            comp_id[i] = cid
            sz = 0
            while st:
                cur = st.pop()
                sz += 1
                for nxt in adj_o[cur]:
                    if comp_id[nxt] == -1:
                        comp_id[nxt] = cid
                        st.append(nxt)
            comp_sizes.append(sz)
            cid += 1

    c_ge1: list[int] = []
    c_ge2: list[int] = []
    br_pairs_m: list[int] = []
    co_cross: set[tuple[int, int]] = set()
    co_same: set[tuple[int, int]] = set()
    for oset in m_to_o:
        comps = {int(comp_id[o]) for o in oset}
        m1 = len(comps)
        m2 = sum(1 for c in comps if comp_sizes[c] >= 2)
        c_ge1.append(m1)
        c_ge2.append(m2)
        br_pairs_m.append(m1 * (m1 - 1) // 2)
        olist = sorted(oset)
        for a_i in range(len(olist)):
            oa = olist[a_i]
            ca = int(comp_id[oa])
            for b_i in range(a_i + 1, len(olist)):
                ob = olist[b_i]
                if ca == int(comp_id[ob]):
                    co_same.add((oa, ob))
                else:
                    co_cross.add((oa, ob))

    n_cross = len(co_cross)
    n_same = len(co_same)
    tot_co = n_cross + n_same
    return {
        "dist_oct4_comp_ge1": float(np.mean(c_ge1)),
        "dist_oct4_comp_ge2": float(np.mean(c_ge2)),
        "frac_med1_bridge_ge1": float(np.mean([x >= 2 for x in c_ge1])),
        "frac_med1_bridge_ge2": float(np.mean([x >= 2 for x in c_ge2])),
        "bridged_pairs_per_med1": float(np.mean(br_pairs_m)),
        "sys_cross_cluster_pairs": float(n_cross),
        "sys_same_cluster_pairs": float(n_same),
        "sys_cross_cluster_share": float(n_cross / tot_co) if tot_co > 0 else np.nan,
    }


def dna_conformation_metrics(pos_dna: np.ndarray, L: float) -> tuple[float, float]:
    """Unwrap 200-bp (2 x 200 nt) dsDNA across PBC and compute Rg and 5-bp-centroid end-to-end distance."""
    # Strand A: 0..199, Strand B: 200..399 (antiparallel: B[199] pairs with A[0], B[0] with A[199])
    def unwrap_strand(coords: np.ndarray) -> np.ndarray:
        diffs = np.diff(coords, axis=0)
        diffs -= np.round(diffs / L) * L
        out = np.empty_like(coords)
        out[0] = coords[0]
        out[1:] = coords[0] + np.cumsum(diffs, axis=0)
        return out

    s1 = unwrap_strand(pos_dna[:200])
    s2 = unwrap_strand(pos_dna[200:])
    # Align s2 to s1 using nearest complementary image at duplex midpoint (s1[100] <-> s2[99])
    shift = np.round((s2[99] - s1[100]) / L) * L
    s2 -= shift
    full = np.vstack([s1, s2])
    com = full.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((full - com) ** 2, axis=1))))
    # Terminal 5-bp centroids: end1 = s1[0:5] + s2[195:200], end2 = s1[195:200] + s2[0:5]
    end1 = np.vstack([s1[:5], s2[195:]]).mean(axis=0)
    end2 = np.vstack([s1[195:], s2[:5]]).mean(axis=0)
    e2e = float(np.linalg.norm(end2 - end1))
    return rg, e2e


def exchange_stats(binary_mat: np.ndarray, stride_ns: float = 4.0) -> dict[str, float]:
    """binary_mat: (T, N_chains) bool."""
    if binary_mat.shape[1] == 0:
        return {
            "trans_4ns": np.nan,
            "trans_20ns": np.nan,
            "frac_visited_both": np.nan,
            "frac_always_in": np.nan,
            "frac_never_in": np.nan,
            "mean_dwell_ns": np.nan,
        }
    trans4 = np.sum(binary_mat[1:] != binary_mat[:-1], axis=0)
    sub20 = binary_mat[::5]
    trans20 = np.sum(sub20[1:] != sub20[:-1], axis=0)
    ever_in = np.any(binary_mat, axis=0)
    ever_out = np.any(~binary_mat, axis=0)
    both = ever_in & ever_out
    always_in = ever_in & (~ever_out)
    never_in = ~ever_in

    dwells: list[float] = []
    for c in range(binary_mat.shape[1]):
        col = binary_mat[:, c]
        run = 0
        for val in col:
            if val:
                run += 1
            elif run > 0:
                dwells.append(run * stride_ns)
                run = 0
        if run > 0:
            dwells.append(run * stride_ns)
    return {
        "trans_4ns": float(np.mean(trans4)),
        "trans_20ns": float(np.mean(trans20)),
        "frac_visited_both": float(np.mean(both)),
        "frac_always_in": float(np.mean(always_in)),
        "frac_never_in": float(np.mean(never_in)),
        "mean_dwell_ns": float(np.mean(dwells)) if dwells else np.nan,
    }


def analyze_one_task(task: TaskSpec) -> dict[str, Any]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    L = task.box_nm[0]
    box = task.box_nm
    V = task.volume_nm3
    dna_mol = int(layout.dna_mol_indices[0])
    n_prot = len(layout.protein_mol_indices)
    n_oct4 = len(layout.oct4_mol_indices)
    n_med1 = len(layout.med1_mol_indices)
    med1_set = set(int(x) for x in layout.med1_mol_indices)
    oct4_set = set(int(x) for x in layout.oct4_mol_indices)

    u = mda.Universe(str(task.task_dir / "start.pdb"), str(task.task_dir / "output.dcd"))
    assert len(u.trajectory) >= 5000, f"{task.task_id} has only {len(u.trajectory)} frames"

    # Base 80^3 fractional grid for exact jittered accessible shell volumes
    g1d = (np.arange(GRID_N, dtype=np.float64) + 0.5) / GRID_N
    gx, gy, gz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    base_grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * L
    v_probe = V / float(GRID_N ** 3)
    rng = np.random.default_rng(abs(hash(("r15_vol", task.task_id))) % (2 ** 32))

    # Accumulators over 1,000 production frames (1001..4997)
    prod_frame_set = set(SAMPLED_FRAMES)
    n_prod = len(SAMPLED_FRAMES)

    # Radial bin accumulators (counts over bins 0..39 + overflow >= 40)
    vol_bins = np.zeros(N_BINS + 1, dtype=np.float64)
    counts_all = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    counts_lnk = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    zone_vol = {z[0]: 0.0 for z in ZONES}
    zone_all = {sp: {z[0]: 0.0 for z in ZONES} for sp in ("ALL", "OCT4", "MED1")}
    zone_lnk = {sp: {z[0]: 0.0 for z in ZONES} for sp in ("ALL", "OCT4", "MED1")}

    # Framewise production scalar lists
    scalar_lists: dict[str, list[float]] = {k: [] for k in (
        "direct_lcc_frac", "free_chain_frac", "deg_OCT4", "deg_MED1",
        "direct_all_n", "second_all_n", "third_plus_all_n", "indirect_all_n", "linked_all_n",
        "direct_all_frac", "second_all_frac", "third_plus_all_frac", "indirect_all_frac", "linked_all_frac",
        "direct_OCT4_n", "indirect_OCT4_n", "linked_OCT4_n",
        "direct_OCT4_frac", "indirect_OCT4_frac", "linked_OCT4_frac", "oct4_indirect_share_of_linked",
        "direct_MED1_n", "indirect_MED1_n", "linked_MED1_n",
        "direct_MED1_frac", "indirect_MED1_frac", "linked_MED1_frac",
        "parent_med1_direct_n",
        "ALL_all_d90", "ALL_linked_d90", "ALL_linked_res_frac",
        "OCT4_all_d90", "OCT4_linked_d90", "OCT4_linked_res_frac",
        "MED1_all_d90", "MED1_linked_d90", "MED1_linked_res_frac",
        "dna_rg_nm", "dna_e2e_nm",
        "dist_oct4_comp_ge1", "dist_oct4_comp_ge2",
        "frac_med1_bridge_ge1", "frac_med1_bridge_ge2",
        "bridged_pairs_per_med1", "sys_cross_cluster_pairs", "sys_same_cluster_pairs", "sys_cross_cluster_share",
    )}

    # 1-us block accumulators across full 0-5 us (blocks 0..4)
    block_recs: list[dict[str, float]] = []
    # Exchange state arrays over 1-5 us
    lnk_oct4_mat = np.zeros((n_prod, n_oct4), dtype=bool)
    dir_oct4_mat = np.zeros((n_prod, n_oct4), dtype=bool)
    lnk_med1_mat = np.zeros((n_prod, n_med1), dtype=bool)
    dir_med1_mat = np.zeros((n_prod, n_med1), dtype=bool)

    prod_idx = 0
    for frame in ALL_FRAMES_5US:
        u.trajectory[frame - 1]
        pos = np.mod(u.atoms.positions.astype(np.float64) / 10.0, L)
        edges = build_contact_edges(pos, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        dists_graph = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)

        lcc_f, free_f, deg_o, deg_m = direct_protein_graph_stats(
            n_prot, layout.protein_mol_indices, med1_set, oct4_set, edges
        )
        p_layers = dists_graph[layout.protein_mol_indices]
        dir_n = int(np.sum(p_layers == 1))
        sec_n = int(np.sum(p_layers == 2))
        trd_n = int(np.sum(p_layers >= 3))
        ind_n = sec_n + trd_n
        lnk_n = dir_n + ind_n

        # Nearest-DNA distance for all protein beads
        dna_pos = pos[layout.atom_is_dna]
        dna_tree = cKDTree(dna_pos, boxsize=box)
        prot_pos = pos[layout.atom_is_protein]
        d_prot, _ = dna_tree.query(prot_pos, k=1)

        atom_linked = dists_graph[layout.atom_mol] >= 1
        prot_linked_mask = atom_linked[layout.atom_is_protein]
        d90_all_lnk = float(np.quantile(d_prot[prot_linked_mask], 0.90)) if np.any(prot_linked_mask) else np.nan

        # Record 1-us block entry (0..4)
        blk = min((frame - 1) // 1000, 4)
        block_recs.append({
            "block": blk,
            "direct_lcc_frac": lcc_f,
            "direct_all_frac": dir_n / n_prot,
            "linked_all_frac": lnk_n / n_prot,
            "ALL_linked_d90": d90_all_lnk,
        })

        if frame not in prod_frame_set:
            continue

        # Species layer counts
        o_layers = dists_graph[layout.oct4_mol_indices]
        m_layers = dists_graph[layout.med1_mol_indices]
        o_dir = int(np.sum(o_layers == 1))
        o_ind = int(np.sum(o_layers >= 2))
        o_lnk = o_dir + o_ind
        m_dir = int(np.sum(m_layers == 1)) if n_med1 > 0 else 0
        m_ind = int(np.sum(m_layers >= 2)) if n_med1 > 0 else 0
        m_lnk = m_dir + m_ind

        # Parent-collapsed MED1 direct DNA count
        if n_med1 > 0:
            direct_parents = {
                int(layout.parent_med1[m])
                for m, lay in zip(layout.med1_mol_indices, m_layers)
                if lay == 1
            }
            p_med1_dir = float(len(direct_parents))
        else:
            p_med1_dir = np.nan

        # Exchange matrices
        lnk_oct4_mat[prod_idx] = o_layers >= 1
        dir_oct4_mat[prod_idx] = o_layers == 1
        if n_med1 > 0:
            lnk_med1_mat[prod_idx] = m_layers >= 1
            dir_med1_mat[prod_idx] = m_layers == 1
        prod_idx += 1

        # Exact accessible shell volume via jittered 80^3 grid
        shift = rng.uniform(0.0, L / GRID_N, size=3)
        grid_pts = np.mod(base_grid + shift, L)
        d_grid, _ = dna_tree.query(grid_pts, k=1)
        g_idx = np.minimum(np.floor(d_grid / RADIAL_BIN_NM).astype(np.int32), N_BINS)
        vol_bins += np.bincount(g_idx, minlength=N_BINS + 1) * v_probe
        for zname, zlo, zhi in ZONES:
            zone_vol[zname] += float(np.sum((d_grid >= zlo) & (d_grid < zhi))) * v_probe

        # Species masks within protein atoms
        prot_is_o = layout.atom_is_oct4[layout.atom_is_protein]
        prot_is_m = layout.atom_is_med1[layout.atom_is_protein]

        for sp, smask in (("ALL", np.ones_like(prot_is_o)), ("OCT4", prot_is_o), ("MED1", prot_is_m)):
            if not np.any(smask):
                scalar_lists[f"{sp}_all_d90"].append(np.nan)
                scalar_lists[f"{sp}_linked_d90"].append(np.nan)
                scalar_lists[f"{sp}_linked_res_frac"].append(np.nan)
                continue
            ds = d_prot[smask]
            lm = prot_linked_mask[smask]
            scalar_lists[f"{sp}_all_d90"].append(float(np.quantile(ds, 0.90)))
            scalar_lists[f"{sp}_linked_d90"].append(float(np.quantile(ds[lm], 0.90)) if np.any(lm) else np.nan)
            scalar_lists[f"{sp}_linked_res_frac"].append(float(np.mean(lm)))

            b_all = np.minimum(np.floor(ds / RADIAL_BIN_NM).astype(np.int32), N_BINS)
            counts_all[sp] += np.bincount(b_all, minlength=N_BINS + 1)
            if np.any(lm):
                b_lnk = np.minimum(np.floor(ds[lm] / RADIAL_BIN_NM).astype(np.int32), N_BINS)
                counts_lnk[sp] += np.bincount(b_lnk, minlength=N_BINS + 1)
            for zname, zlo, zhi in ZONES:
                zm = (ds >= zlo) & (ds < zhi)
                zone_all[sp][zname] += float(np.sum(zm))
                zone_lnk[sp][zname] += float(np.sum(zm & lm))

        # DNA conformation
        dna_rg, dna_e2e = dna_conformation_metrics(dna_pos, L)

        # Direct OCT4 cross-cluster bridging
        br = oct4_bridging_frame_stats(layout.med1_mol_indices, layout.oct4_mol_indices, edges)

        # Append scalar values
        scalar_lists["direct_lcc_frac"].append(lcc_f)
        scalar_lists["free_chain_frac"].append(free_f)
        scalar_lists["deg_OCT4"].append(deg_o)
        scalar_lists["deg_MED1"].append(deg_m)
        scalar_lists["direct_all_n"].append(float(dir_n))
        scalar_lists["second_all_n"].append(float(sec_n))
        scalar_lists["third_plus_all_n"].append(float(trd_n))
        scalar_lists["indirect_all_n"].append(float(ind_n))
        scalar_lists["linked_all_n"].append(float(lnk_n))
        scalar_lists["direct_all_frac"].append(dir_n / n_prot)
        scalar_lists["second_all_frac"].append(sec_n / n_prot)
        scalar_lists["third_plus_all_frac"].append(trd_n / n_prot)
        scalar_lists["indirect_all_frac"].append(ind_n / n_prot)
        scalar_lists["linked_all_frac"].append(lnk_n / n_prot)
        scalar_lists["direct_OCT4_n"].append(float(o_dir))
        scalar_lists["indirect_OCT4_n"].append(float(o_ind))
        scalar_lists["linked_OCT4_n"].append(float(o_lnk))
        scalar_lists["direct_OCT4_frac"].append(o_dir / n_oct4 if n_oct4 else np.nan)
        scalar_lists["indirect_OCT4_frac"].append(o_ind / n_oct4 if n_oct4 else np.nan)
        scalar_lists["linked_OCT4_frac"].append(o_lnk / n_oct4 if n_oct4 else np.nan)
        scalar_lists["oct4_indirect_share_of_linked"].append(o_ind / o_lnk if o_lnk > 0 else np.nan)
        scalar_lists["direct_MED1_n"].append(float(m_dir) if n_med1 else np.nan)
        scalar_lists["indirect_MED1_n"].append(float(m_ind) if n_med1 else np.nan)
        scalar_lists["linked_MED1_n"].append(float(m_lnk) if n_med1 else np.nan)
        scalar_lists["direct_MED1_frac"].append(m_dir / n_med1 if n_med1 else np.nan)
        scalar_lists["indirect_MED1_frac"].append(m_ind / n_med1 if n_med1 else np.nan)
        scalar_lists["linked_MED1_frac"].append(m_lnk / n_med1 if n_med1 else np.nan)
        scalar_lists["parent_med1_direct_n"].append(p_med1_dir)
        scalar_lists["dna_rg_nm"].append(dna_rg)
        scalar_lists["dna_e2e_nm"].append(dna_e2e)
        for bk, bv in br.items():
            scalar_lists[bk].append(bv)

    # Summarize scalar row
    base_sys = BASE_MAP[task.system]
    scalar_row: dict[str, Any] = {
        "system": task.system,
        "base_system": base_sys,
        "salt_mM": task.salt_mM,
        "replicate": task.replicate,
        "box_nm": L,
    }
    for k, vals in scalar_lists.items():
        arr = np.asarray(vals, dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        scalar_row[k] = float(valid.mean()) if len(valid) > 0 else np.nan

    # Bulk residue concentrations (mM)
    n_res_by_sp = {
        "ALL": int(np.sum(layout.atom_is_protein)),
        "OCT4": int(np.sum(layout.atom_is_oct4)),
        "MED1": int(np.sum(layout.atom_is_med1)),
    }
    bulk_mM = {sp: (n_res_by_sp[sp] / V) * NM3_TO_MM for sp in ("ALL", "OCT4", "MED1")}

    # Radial profile rows (bins 0..39)
    radial_rows: list[dict[str, Any]] = []
    for sp in ("ALL", "OCT4", "MED1"):
        if n_res_by_sp[sp] == 0:
            continue
        for bi in range(N_BINS):
            vb = vol_bins[bi]
            ca = (counts_all[sp][bi] / vb) * NM3_TO_MM if vb > 0 else np.nan
            cl = (counts_lnk[sp][bi] / vb) * NM3_TO_MM if vb > 0 else np.nan
            fl = counts_lnk[sp][bi] / counts_all[sp][bi] if counts_all[sp][bi] > 0 else np.nan
            radial_rows.append({
                "system": task.system,
                "base_system": base_sys,
                "salt_mM": task.salt_mM,
                "replicate": task.replicate,
                "species": sp,
                "r_nm": float(BIN_CENTERS[bi]),
                "c_all_mM": ca,
                "c_linked_mM": cl,
                "g_all": ca / bulk_mM[sp] if bulk_mM[sp] > 0 else np.nan,
                "g_linked": cl / bulk_mM[sp] if bulk_mM[sp] > 0 else np.nan,
                "f_linked": fl,
            })

    # Radial zone rows
    zone_rows: list[dict[str, Any]] = []
    for sp in ("ALL", "OCT4", "MED1"):
        if n_res_by_sp[sp] == 0:
            continue
        for zname, _, _ in ZONES:
            zv = zone_vol[zname]
            ca = (zone_all[sp][zname] / zv) * NM3_TO_MM if zv > 0 else np.nan
            cl = (zone_lnk[sp][zname] / zv) * NM3_TO_MM if zv > 0 else np.nan
            fl = zone_lnk[sp][zname] / zone_all[sp][zname] if zone_all[sp][zname] > 0 else np.nan
            zone_rows.append({
                "system": task.system,
                "base_system": base_sys,
                "salt_mM": task.salt_mM,
                "replicate": task.replicate,
                "species": sp,
                "zone": zname,
                "c_all_mM": ca,
                "c_linked_mM": cl,
                "g_all": ca / bulk_mM[sp] if bulk_mM[sp] > 0 else np.nan,
                "f_linked": fl,
            })

    # 1-us block rows
    bdf = pd.DataFrame(block_recs)
    block_rows: list[dict[str, Any]] = []
    for blk, sub in bdf.groupby("block", sort=True):
        block_rows.append({
            "system": task.system,
            "base_system": base_sys,
            "salt_mM": task.salt_mM,
            "replicate": task.replicate,
            "block_idx": int(blk),
            "block_label": f"{int(blk)}-{int(blk)+1} us",
            "direct_lcc_frac": float(sub["direct_lcc_frac"].mean()),
            "direct_all_frac": float(sub["direct_all_frac"].mean()),
            "linked_all_frac": float(sub["linked_all_frac"].mean()),
            "ALL_linked_d90": float(sub["ALL_linked_d90"].dropna().mean()),
        })

    # Exchange rows
    exch_rows: list[dict[str, Any]] = []
    for sp, st_name, mat in (
        ("OCT4", "DNA_linked", lnk_oct4_mat),
        ("OCT4", "direct_DNA", dir_oct4_mat),
        ("MED1", "DNA_linked", lnk_med1_mat),
        ("MED1", "direct_DNA", dir_med1_mat),
    ):
        if mat.shape[1] == 0:
            continue
        es = exchange_stats(mat, stride_ns=4.0)
        exch_rows.append({
            "system": task.system,
            "base_system": base_sys,
            "salt_mM": task.salt_mM,
            "replicate": task.replicate,
            "species": sp,
            "state": st_name,
            **es,
        })

    print(
        f"[DONE] {task.task_id:24s} ({task.salt_mM:5.0f} mM) ({time.perf_counter()-t0:5.1f}s) | "
        f"LCC={scalar_row['direct_lcc_frac']:.3f}, dir={scalar_row['direct_all_n']:.1f}, "
        f"ind={scalar_row['indirect_all_n']:.1f}, d90={scalar_row['ALL_linked_d90']:.2f} nm",
        flush=True,
    )
    return {
        "scalar": scalar_row,
        "radial": radial_rows,
        "zones": zone_rows,
        "blocks": block_rows,
        "exchange": exch_rows,
    }


def summarize_group(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        for col in value_cols:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            n = len(vals)
            rec[f"{col}_mean"] = float(vals.mean()) if n > 0 else np.nan
            rec[f"{col}_sd"] = float(vals.std(ddof=1)) if n > 1 else np.nan
            rec[f"{col}_n"] = n
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_split_contrasts(rep_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for salt in (82.0, 150.0):
        f_df = rep_df[(rep_df["salt_mM"] == salt) & (rep_df["base_system"] == "M10O90D1")].set_index("replicate")
        s_df = rep_df[(rep_df["salt_mM"] == salt) & (rep_df["base_system"] == "M10O90D1-S2")].set_index("replicate")
        reps = sorted(set(f_df.index) & set(s_df.index))
        for m in metrics:
            fv = f_df.loc[reps, m].to_numpy(dtype=np.float64)
            sv = s_df.loc[reps, m].to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(fv)) and np.all(np.isfinite(sv))):
                continue
            diff = sv - fv
            pct = 100.0 * diff / fv
            rows.append({
                "salt_mM": salt,
                "metric": m,
                "full_mean": float(fv.mean()),
                "full_sd": float(fv.std(ddof=1)),
                "split2_mean": float(sv.mean()),
                "split2_sd": float(sv.std(ddof=1)),
                "delta_mean": float(diff.mean()),
                "delta_sd": float(diff.std(ddof=1)),
                "pct_delta_mean": float(pct.mean()),
                "pct_delta_sd": float(pct.std(ddof=1)),
                "n": len(reps),
            })
    return pd.DataFrame(rows)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    orig_tasks = load_orig_tasks(ORIG_SYSTEMS)
    rev_tasks = load_rev_tasks(REV_SYSTEMS)
    tasks = orig_tasks + rev_tasks
    assert len(tasks) == 18, f"Expected 18 tasks (9 x 82 mM + 9 x 150 mM), got {len(tasks)}"

    print(f"Running R1.5 salt-sensitivity analysis across {len(tasks)} trajectories (16 workers)...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(analyze_one_task, tasks))
    print(f"Completed all {len(tasks)} trajectories in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 1. Scalar tables
    rep_df = pd.DataFrame([r["scalar"] for r in results])
    scalar_val_cols = [c for c in rep_df.columns if c not in ("system", "base_system", "salt_mM", "replicate", "box_nm")]
    grp_df = summarize_group(rep_df, ["system", "base_system", "salt_mM"], scalar_val_cols)
    rep_df.to_csv(TABLES_DIR / "r1_5_scalar_summary_by_replicate.csv", index=False)
    grp_df.to_csv(TABLES_DIR / "r1_5_scalar_summary_group.csv", index=False)

    # 2. Matched Split-2 vs Full contrasts at 82 mM and 150 mM
    contrast_df = compute_split_contrasts(rep_df, scalar_val_cols)
    contrast_df.to_csv(TABLES_DIR / "r1_5_split_contrasts_by_salt.csv", index=False)

    # 3. Radial profiles
    rad_rep = pd.DataFrame([x for r in results for x in r["radial"]])
    rad_grp = summarize_group(
        rad_rep,
        ["system", "base_system", "salt_mM", "species", "r_nm"],
        ["c_all_mM", "c_linked_mM", "g_all", "g_linked", "f_linked"],
    )
    rad_rep.to_csv(TABLES_DIR / "r1_5_radial_profiles_by_replicate.csv", index=False)
    rad_grp.to_csv(TABLES_DIR / "r1_5_radial_profiles_group.csv", index=False)

    # 4. Radial zones
    z_rep = pd.DataFrame([x for r in results for x in r["zones"]])
    z_grp = summarize_group(
        z_rep,
        ["system", "base_system", "salt_mM", "species", "zone"],
        ["c_all_mM", "c_linked_mM", "g_all", "f_linked"],
    )
    z_rep.to_csv(TABLES_DIR / "r1_5_radial_zones_by_replicate.csv", index=False)
    z_grp.to_csv(TABLES_DIR / "r1_5_radial_zones_group.csv", index=False)

    # 5. 1-us convergence blocks
    b_rep = pd.DataFrame([x for r in results for x in r["blocks"]])
    b_grp = summarize_group(
        b_rep,
        ["system", "base_system", "salt_mM", "block_idx", "block_label"],
        ["direct_lcc_frac", "direct_all_frac", "linked_all_frac", "ALL_linked_d90"],
    )
    b_rep.to_csv(TABLES_DIR / "r1_5_blocks_1us_by_replicate.csv", index=False)
    b_grp.to_csv(TABLES_DIR / "r1_5_blocks_1us_group.csv", index=False)

    # 6. Exchange diagnostics
    e_rep = pd.DataFrame([x for r in results for x in r["exchange"]])
    e_grp = summarize_group(
        e_rep,
        ["system", "base_system", "salt_mM", "species", "state"],
        ["trans_4ns", "trans_20ns", "frac_visited_both", "frac_always_in", "frac_never_in", "mean_dwell_ns"],
    )
    e_rep.to_csv(TABLES_DIR / "r1_5_exchange_by_replicate.csv", index=False)
    e_grp.to_csv(TABLES_DIR / "r1_5_exchange_group.csv", index=False)

    print(f"Saved all R1.5 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

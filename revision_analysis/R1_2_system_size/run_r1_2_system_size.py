#!/usr/bin/env python3
"""R1.2 Analysis (A5): Representative 1x vs. 2x system-size check (M10O90D1 vs. 2x_M10O90D1).

Compares:
  - 1x M10O90D1:    10 MED1 +  90 OCT4 + 1 DNA in L =  82.668389 nm (V =   564,961 nm^3)
  - 2x 2x_M10O90D1: 20 MED1 + 180 OCT4 + 1 DNA in L = 104.155643 nm (V = 1,129,922 nm^3)
Identical 141.70 mM residue concentration, [MED1] = 29.39 uM, [OCT4] = 264.53 uM, 82 mM salt;
exact 2x box volume and 0.5x [DNA] (2.94 -> 1.47 uM).

Automatically detects all DONE replicates of 2x_M10O90D1 (pilot n=1 now, full n=3 once complete).
Uses identical 80^3 jittered accessible-volume grid, 1,000 production frames (1.001-4.997 us),
0-5 us 1-us convergence blocks, DNA layers, d90_linked vs d90_all, OCT4 cross-cluster bridging,
and DNA conformation metrics as R1.1, R1.3, R1.4, and R1.5.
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
R12_DIR = Path(__file__).resolve().parent
TABLES_DIR = R12_DIR / "tables"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))
sys.path.insert(0, str(ANALYSIS_ROOT / "R1_5_salt_sensitivity"))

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
from run_r1_5_salt_sensitivity import (
    direct_protein_graph_stats,
    dna_conformation_metrics,
    exchange_stats,
    oct4_bridging_frame_stats,
)

RADIAL_MAX_NM = 45.0
N_BINS = 45
BIN_EDGES = np.linspace(0.0, RADIAL_MAX_NM, N_BINS + 1)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
GRID_N = 80  # 512,000 jittered volume probes/frame
ZONES = (
    ("core_0_5", 0.0, 5.0),
    ("inner_5_15", 5.0, 15.0),
    ("periph_15_30", 15.0, 30.0),
    ("distal_gt30", 30.0, 1e6),
)
ALL_FRAMES_5US = tuple(range(1, 5001, 4))  # 1,250 frames: 0-5 us at 4-ns stride


def analyze_one(task: TaskSpec) -> dict[str, Any]:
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
    assert len(u.trajectory) == 5000, f"{task.task_id}: expected 5000 frames, got {len(u.trajectory)}"

    # Bulk residue concentrations (mM)
    c_bulk = {
        "ALL": (int(np.sum(layout.atom_is_protein)) / V) * NM3_TO_MM,
        "OCT4": (int(np.sum(layout.atom_is_oct4)) / V) * NM3_TO_MM,
        "MED1": (int(np.sum(layout.atom_is_med1)) / V) * NM3_TO_MM,
    }

    # Base 80^3 fractional grid for exact jittered accessible shell volumes
    g1d = (np.arange(GRID_N, dtype=np.float64) + 0.5) / GRID_N
    gx, gy, gz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    base_grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * L
    v_probe = V / float(GRID_N ** 3)
    rng = np.random.default_rng(abs(hash(("r12_vol", task.task_id))) % (2 ** 32))

    prod_set = set(SAMPLED_FRAMES)
    n_prod = len(SAMPLED_FRAMES)

    vol_bins = np.zeros(N_BINS + 1, dtype=np.float64)
    counts_all = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    counts_lnk = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    zone_vol = {z[0]: 0.0 for z in ZONES}
    zone_all = {sp: {z[0]: 0.0 for z in ZONES} for sp in ("ALL", "OCT4", "MED1")}
    zone_lnk = {sp: {z[0]: 0.0 for z in ZONES} for sp in ("ALL", "OCT4", "MED1")}

    prot_is_o = layout.atom_is_oct4[layout.atom_is_protein]
    prot_is_m = layout.atom_is_med1[layout.atom_is_protein]
    sp_masks = {"ALL": np.ones_like(prot_is_o), "OCT4": prot_is_o, "MED1": prot_is_m}

    slists: dict[str, list[float]] = {k: [] for k in (
        "direct_lcc_frac", "direct_lcc_n", "free_chain_frac", "deg_OCT4", "deg_MED1",
        "direct_all_n", "second_all_n", "third_plus_all_n", "indirect_all_n", "linked_all_n",
        "direct_all_frac", "indirect_all_frac", "linked_all_frac",
        "direct_OCT4_n", "indirect_OCT4_n", "linked_OCT4_n", "oct4_indirect_share",
        "direct_MED1_n", "indirect_MED1_n", "linked_MED1_n", "linked_MED1_frac",
        "ALL_all_d90", "ALL_linked_d90", "ALL_linked_res_frac",
        "OCT4_all_d90", "OCT4_linked_d90",
        "MED1_all_d90", "MED1_linked_d90",
        "dna_rg_nm", "dna_e2e_nm",
        "dist_oct4_comp_ge1", "dist_oct4_comp_ge2", "frac_med1_bridge_ge1", "frac_med1_bridge_ge2",
        "bridged_pairs_per_med1", "sys_cross_cluster_pairs", "sys_same_cluster_pairs", "sys_cross_cluster_share",
    )}
    block_recs: list[dict[str, float]] = []
    lnk_oct4 = np.zeros((n_prod, n_oct4), dtype=bool)
    dir_oct4 = np.zeros((n_prod, n_oct4), dtype=bool)
    lnk_med1 = np.zeros((n_prod, n_med1), dtype=bool)
    dir_med1 = np.zeros((n_prod, n_med1), dtype=bool)

    prod_idx = 0
    for frame in ALL_FRAMES_5US:
        u.trajectory[frame - 1]
        raw_pos = u.atoms.positions.astype(np.float64) / 10.0
        assert np.all(np.isfinite(raw_pos)), f"Non-finite coords in {task.task_id} frame {frame}"
        pos = np.mod(raw_pos, L)
        pos[pos >= L] = 0.0
        edges = build_contact_edges(pos, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        lcc_f, free_f, deg_o, deg_m = direct_protein_graph_stats(
            n_prot, layout.protein_mol_indices, med1_set, oct4_set, edges
        )
        dists = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)
        p_lay = dists[layout.protein_mol_indices]
        o_lay = dists[layout.oct4_mol_indices]
        m_lay = dists[layout.med1_mol_indices]

        d_n = int(np.sum(p_lay == 1))
        s_n = int(np.sum(p_lay == 2))
        t_n = int(np.sum(p_lay >= 3))
        i_n = s_n + t_n
        l_n = d_n + i_n

        dna_pos = pos[layout.atom_is_dna]
        tree = cKDTree(dna_pos, boxsize=box)
        d_prot, _ = tree.query(pos[layout.atom_is_protein], k=1)
        lm_all = (dists[layout.atom_mol] >= 1)[layout.atom_is_protein]
        d90_lnk_all = float(np.quantile(d_prot[lm_all], 0.90)) if np.any(lm_all) else np.nan

        blk = min((frame - 1) // 1000, 4)
        block_recs.append({
            "block_idx": blk,
            "direct_lcc_frac": lcc_f,
            "direct_all_n": float(d_n),
            "indirect_all_n": float(i_n),
            "linked_all_n": float(l_n),
            "ALL_linked_d90": d90_lnk_all,
        })

        if frame not in prod_set:
            continue

        # Accessible shell volume via 80^3 jittered grid (every 10th prod frame = 100 frames = 51.2M probes -> <0.05% error)
        if prod_idx % 10 == 0:
            shift = rng.uniform(0.0, L / GRID_N, size=3)
            probes = np.mod(base_grid + shift, L)
            probes[probes >= L] = 0.0
            d_grid, _ = tree.query(probes, k=1)
            gb = np.minimum(np.floor(d_grid).astype(np.int32), N_BINS)
            vol_bins += np.bincount(gb, minlength=N_BINS + 1) * v_probe * 10.0
            for zname, r0, r1 in ZONES:
                zone_vol[zname] += float(np.sum((d_grid >= r0) & (d_grid < r1))) * v_probe * 10.0

        for sp, sm in sp_masks.items():
            ds = d_prot[sm]
            lm = lm_all[sm]
            slists[f"{sp}_all_d90"].append(float(np.quantile(ds, 0.90)))
            slists[f"{sp}_linked_d90"].append(float(np.quantile(ds[lm], 0.90)) if np.any(lm) else np.nan)
            if sp == "ALL":
                slists["ALL_linked_res_frac"].append(float(np.mean(lm)))
            ba = np.minimum(np.floor(ds).astype(np.int32), N_BINS)
            counts_all[sp] += np.bincount(ba, minlength=N_BINS + 1)
            if np.any(lm):
                bl = np.minimum(np.floor(ds[lm]).astype(np.int32), N_BINS)
                counts_lnk[sp] += np.bincount(bl, minlength=N_BINS + 1)
            for zname, r0, r1 in ZONES:
                zm = (ds >= r0) & (ds < r1)
                zone_all[sp][zname] += float(np.sum(zm))
                zone_lnk[sp][zname] += float(np.sum(zm & lm))

        o_d = int(np.sum(o_lay == 1))
        o_i = int(np.sum(o_lay >= 2))
        o_l = o_d + o_i
        m_d = int(np.sum(m_lay == 1))
        m_i = int(np.sum(m_lay >= 2))
        m_l = m_d + m_i

        slists["direct_lcc_frac"].append(lcc_f)
        slists["direct_lcc_n"].append(lcc_f * n_prot)
        slists["free_chain_frac"].append(free_f)
        slists["deg_OCT4"].append(deg_o)
        slists["deg_MED1"].append(deg_m)
        slists["direct_all_n"].append(float(d_n))
        slists["second_all_n"].append(float(s_n))
        slists["third_plus_all_n"].append(float(t_n))
        slists["indirect_all_n"].append(float(i_n))
        slists["linked_all_n"].append(float(l_n))
        slists["direct_all_frac"].append(d_n / n_prot)
        slists["indirect_all_frac"].append(i_n / n_prot)
        slists["linked_all_frac"].append(l_n / n_prot)
        slists["direct_OCT4_n"].append(float(o_d))
        slists["indirect_OCT4_n"].append(float(o_i))
        slists["linked_OCT4_n"].append(float(o_l))
        slists["oct4_indirect_share"].append(o_i / o_l if o_l > 0 else np.nan)
        slists["direct_MED1_n"].append(float(m_d))
        slists["indirect_MED1_n"].append(float(m_i))
        slists["linked_MED1_n"].append(float(m_l))
        slists["linked_MED1_frac"].append(m_l / n_med1)

        rg, e2e = dna_conformation_metrics(dna_pos, L)
        slists["dna_rg_nm"].append(rg)
        slists["dna_e2e_nm"].append(e2e)

        br = oct4_bridging_frame_stats(layout.med1_mol_indices, layout.oct4_mol_indices, edges)
        for bk, bv in br.items():
            slists[bk].append(bv)

        lnk_oct4[prod_idx] = o_lay >= 1
        dir_oct4[prod_idx] = o_lay == 1
        lnk_med1[prod_idx] = m_lay >= 1
        dir_med1[prod_idx] = m_lay == 1
        prod_idx += 1

    # Scalar summary
    srow: dict[str, Any] = {"system": task.system, "replicate": task.replicate, "box_nm": L, "n_prot": n_prot}
    for k, vals in slists.items():
        arr = np.asarray(vals, dtype=np.float64)
        v = arr[np.isfinite(arr)]
        srow[k] = float(v.mean()) if len(v) > 0 else np.nan

    # Radial profiles + crossover r_cross
    rad_rows = []
    g_by_sp: dict[str, np.ndarray] = {}
    for sp in ("ALL", "OCT4", "MED1"):
        g_arr = np.full(N_BINS, np.nan)
        for bi in range(N_BINS):
            vb = vol_bins[bi]
            ca = (counts_all[sp][bi] / vb) * NM3_TO_MM if vb > 0 else np.nan
            cl = (counts_lnk[sp][bi] / vb) * NM3_TO_MM if vb > 0 else np.nan
            ga = ca / c_bulk[sp] if (np.isfinite(ca) and c_bulk[sp] > 0) else np.nan
            fl = counts_lnk[sp][bi] / counts_all[sp][bi] if counts_all[sp][bi] > 0 else np.nan
            g_arr[bi] = ga
            rad_rows.append({
                "system": task.system, "replicate": task.replicate, "species": sp,
                "r_nm": float(BIN_CENTERS[bi]), "c_all_mM": ca, "g_all": ga,
                "c_linked_mM": cl, "f_linked": fl,
            })
        g_by_sp[sp] = g_arr

    # Linear interpolation of OCT4-MED1 g_all crossover in r in [2, 20] nm
    diff_mo = g_by_sp["MED1"] - g_by_sp["OCT4"]
    r_cross = np.nan
    for bi in range(2, 22):
        if np.isfinite(diff_mo[bi]) and np.isfinite(diff_mo[bi + 1]) and diff_mo[bi] <= 0.0 < diff_mo[bi + 1]:
            frac = -diff_mo[bi] / (diff_mo[bi + 1] - diff_mo[bi])
            r_cross = float(BIN_CENTERS[bi] + frac * (BIN_CENTERS[bi + 1] - BIN_CENTERS[bi]))
            break
    srow["r_crossover_nm"] = r_cross

    # Zone summary
    zrows = []
    for sp in ("ALL", "OCT4", "MED1"):
        for zname, _, _ in ZONES:
            zv = zone_vol[zname]
            ca = (zone_all[sp][zname] / zv) * NM3_TO_MM if zv > 0 else np.nan
            cl = (zone_lnk[sp][zname] / zv) * NM3_TO_MM if zv > 0 else np.nan
            ga = ca / c_bulk[sp] if (np.isfinite(ca) and c_bulk[sp] > 0) else np.nan
            fl = zone_lnk[sp][zname] / zone_all[sp][zname] if zone_all[sp][zname] > 0 else np.nan
            zrows.append({
                "system": task.system, "replicate": task.replicate, "species": sp, "zone": zname,
                "c_all_mM": ca, "g_all": ga, "c_linked_mM": cl, "f_linked": fl,
            })

    # 1-us block averages
    bdf = pd.DataFrame(block_recs)
    brows = []
    for blk, sub in bdf.groupby("block_idx", sort=True):
        brows.append({
            "system": task.system, "replicate": task.replicate, "block_idx": int(blk),
            "block_label": f"{int(blk)}-{int(blk)+1} us",
            "direct_lcc_frac": float(sub["direct_lcc_frac"].mean()),
            "direct_all_n": float(sub["direct_all_n"].mean()),
            "indirect_all_n": float(sub["indirect_all_n"].mean()),
            "linked_all_n": float(sub["linked_all_n"].mean()),
            "ALL_linked_d90": float(sub["ALL_linked_d90"].dropna().mean()),
        })

    # Exchange kinetics
    erows = []
    for sp, st_name, mat in (
        ("OCT4", "DNA_linked", lnk_oct4), ("OCT4", "direct_DNA", dir_oct4),
        ("MED1", "DNA_linked", lnk_med1), ("MED1", "direct_DNA", dir_med1),
    ):
        erows.append({"system": task.system, "replicate": task.replicate, "species": sp, "state": st_name,
                      **exchange_stats(mat, stride_ns=4.0)})

    print(
        f"[DONE] {task.task_id:20s} ({time.perf_counter()-t0:5.1f}s) | "
        f"dir={srow['direct_all_n']:.1f}, ind={srow['indirect_all_n']:.1f}, lnk={srow['linked_all_n']:.1f}, "
        f"d90_lnk(A/O/M)={srow['ALL_linked_d90']:.2f}/{srow['OCT4_linked_d90']:.2f}/{srow['MED1_linked_d90']:.2f}, "
        f"r_x={r_cross:.2f} nm, dnaRg={srow['dna_rg_nm']:.2f}",
        flush=True,
    )
    return {"scalar": srow, "radial": rad_rows, "zones": zrows, "blocks": brows, "exchange": erows}


def summarize_group(df: pd.DataFrame, gcols: list[str], vcols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(gcols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(gcols, keys))
        for c in vcols:
            v = sub[c].dropna().to_numpy(dtype=np.float64)
            rec[f"{c}_mean"] = float(v.mean()) if len(v) > 0 else np.nan
            rec[f"{c}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            rec[f"{c}_n"] = len(v)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    orig_tasks = load_orig_tasks(("M10O90D1",))
    rev_tasks = [t for t in load_rev_tasks(("2x_M10O90D1",)) if (t.task_dir / "DONE").exists()]
    tasks = orig_tasks + rev_tasks
    print(
        f"Running R1.2 1x vs 2x system-size check: {len(orig_tasks)} x 1x M10O90D1 + "
        f"{len(rev_tasks)} x 2x_M10O90D1 trajectories...",
        flush=True,
    )
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as pool:
        res = list(pool.map(analyze_one, tasks))
    print(f"Completed R1.2 in {time.perf_counter()-t0:.1f}s.", flush=True)

    rep = pd.DataFrame([r["scalar"] for r in res])
    vcols = [c for c in rep.columns if c not in ("system", "replicate", "box_nm", "n_prot")]
    grp = summarize_group(rep, ["system"], vcols)
    rep.to_csv(TABLES_DIR / "r1_2_size_scalar_by_replicate.csv", index=False)
    grp.to_csv(TABLES_DIR / "r1_2_size_scalar_group.csv", index=False)

    rad_rep = pd.DataFrame([x for r in res for x in r["radial"]])
    rad_grp = summarize_group(rad_rep, ["system", "species", "r_nm"], ["c_all_mM", "g_all", "c_linked_mM", "f_linked"])
    rad_grp.to_csv(TABLES_DIR / "r1_2_size_radial_group.csv", index=False)

    z_rep = pd.DataFrame([x for r in res for x in r["zones"]])
    z_grp = summarize_group(z_rep, ["system", "species", "zone"], ["c_all_mM", "g_all", "c_linked_mM", "f_linked"])
    z_grp.to_csv(TABLES_DIR / "r1_2_size_zones_group.csv", index=False)

    b_rep = pd.DataFrame([x for r in res for x in r["blocks"]])
    b_grp = summarize_group(b_rep, ["system", "block_idx", "block_label"],
                            ["direct_lcc_frac", "direct_all_n", "indirect_all_n", "linked_all_n", "ALL_linked_d90"])
    b_grp.to_csv(TABLES_DIR / "r1_2_size_blocks_1us_group.csv", index=False)

    e_rep = pd.DataFrame([x for r in res for x in r["exchange"]])
    e_grp = summarize_group(e_rep, ["system", "species", "state"],
                            ["trans_4ns", "trans_20ns", "frac_visited_both", "frac_always_in", "frac_never_in", "mean_dwell_ns"])
    e_grp.to_csv(TABLES_DIR / "r1_2_size_exchange_group.csv", index=False)

    print(f"Saved R1.2 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

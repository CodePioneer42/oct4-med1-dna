#!/usr/bin/env python3
"""R1.2 / R2.1 / R2.3 Analysis: Concentration-matched 141.70 mM vs. 311.15 mM pure MED1 (+/-DNA, n = 3).

Analyzes all 12 pure-MED1 trajectories (50 intact MED1 chains, 82 mM salt, 5 us each):
  - M50O0_142mM   (141.70 mM, L = 97.483 nm, -DNA, n = 3)
  - M50O0D1_142mM (141.70 mM, L = 97.483 nm, +DNA, n = 3)
  - M50O0         (311.15 mM, L = 75.000 nm, -DNA, n = 3, original reference)
  - M50O0D1       (311.15 mM, L = 75.000 nm, +DNA, n = 3, original reference)

Outputs under revision_analysis/R2_3_slab_and_conc/tables/:
  - r2_3_pure_med1_by_replicate.csv / _group.csv
  - r2_3_pure_med1_dna_contrasts.csv        (matched +DNA vs -DNA at 141.70 mM and 311.15 mM)
  - r2_3_pure_med1_blocks_1us_group.csv     (0-5 us stationarity check)
  - r2_3_pure_med1_f_linked_radial_group.csv (+DNA radial f_linked(r))
  - r2_3_pure_med1_exchange_group.csv       (+DNA direct & DNA-linked exchange kinetics)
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
R23_DIR = Path(__file__).resolve().parent
TABLES_DIR = R23_DIR / "tables"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))

from trajectory_io import (
    PRIMARY_CUTOFF_NM,
    SAMPLED_FRAMES,
    TaskSpec,
    build_contact_edges,
    dna_shortest_path_layers,
    load_molecule_layout,
    load_orig_tasks,
    load_rev_tasks,
)

ALL_FRAMES_5US = tuple(range(1, 5001, 4))  # 1,250 frames: 0-5 us at 4-ns stride
RADIAL_MAX_NM = 45.0
N_BINS = 45
BIN_CENTERS = np.arange(N_BINS, dtype=np.float64) + 0.5


def direct_med1_stats(n_med1: int, med1_mols: np.ndarray, edges: np.ndarray) -> tuple[float, float, float, float]:
    imap = {int(m): i for i, m in enumerate(med1_mols)}
    adj: list[list[int]] = [[] for _ in range(n_med1)]
    n_mm = 0
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui in imap and vi in imap:
            a, b = imap[ui], imap[vi]
            adj[a].append(b)
            adj[b].append(a)
            n_mm += 1
    vis = [False] * n_med1
    best = 0
    free = 0
    degs = []
    for i in range(n_med1):
        d = len(adj[i])
        degs.append(d)
        if d == 0:
            free += 1
        if not vis[i]:
            st = [i]
            vis[i] = True
            sz = 0
            while st:
                c = st.pop()
                sz += 1
                for nxt in adj[c]:
                    if not vis[nxt]:
                        vis[nxt] = True
                        st.append(nxt)
            if sz > best:
                best = sz
    p_mm = n_mm / (n_med1 * (n_med1 - 1) / 2.0)
    return best / n_med1, free / n_med1, float(np.mean(degs)), p_mm


def unwrap_rg(coords: np.ndarray, L: float) -> float:
    d = np.diff(coords, axis=0)
    d -= np.round(d / L) * L
    out = np.empty_like(coords)
    out[0] = coords[0]
    out[1:] = coords[0] + np.cumsum(d, axis=0)
    return float(np.sqrt(np.mean(np.sum((out - out.mean(axis=0)) ** 2, axis=1))))


def dna_rg_e2e(pos_dna: np.ndarray, L: float) -> tuple[float, float]:
    def unwrap(c: np.ndarray) -> np.ndarray:
        d = np.diff(c, axis=0)
        d -= np.round(d / L) * L
        out = np.empty_like(c)
        out[0] = c[0]
        out[1:] = c[0] + np.cumsum(d, axis=0)
        return out

    s1 = unwrap(pos_dna[:200])
    s2 = unwrap(pos_dna[200:])
    s2 -= np.round((s2[99] - s1[100]) / L) * L
    full = np.vstack([s1, s2])
    rg = float(np.sqrt(np.mean(np.sum((full - full.mean(axis=0)) ** 2, axis=1))))
    e1 = np.vstack([s1[:5], s2[195:]]).mean(axis=0)
    e2 = np.vstack([s1[195:], s2[:5]]).mean(axis=0)
    return rg, float(np.linalg.norm(e2 - e1))


def exchange_stats(binary_mat: np.ndarray, stride_ns: float = 4.0) -> dict[str, float]:
    t4 = np.sum(binary_mat[1:] != binary_mat[:-1], axis=0)
    sub20 = binary_mat[::5]
    t20 = np.sum(sub20[1:] != sub20[:-1], axis=0)
    ever_in = np.any(binary_mat, axis=0)
    ever_out = np.any(~binary_mat, axis=0)
    dwells: list[float] = []
    for c in range(binary_mat.shape[1]):
        run = 0
        for val in binary_mat[:, c]:
            if val:
                run += 1
            elif run > 0:
                dwells.append(run * stride_ns)
                run = 0
        if run > 0:
            dwells.append(run * stride_ns)
    return {
        "trans_4ns": float(np.mean(t4)),
        "trans_20ns": float(np.mean(t20)),
        "frac_visited_both": float(np.mean(ever_in & ever_out)),
        "frac_always_in": float(np.mean(ever_in & (~ever_out))),
        "frac_never_in": float(np.mean(~ever_in)),
        "mean_dwell_ns": float(np.mean(dwells)) if dwells else np.nan,
    }


def analyze_one(task: TaskSpec) -> dict[str, Any]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    L = task.box_nm[0]
    box = task.box_nm
    V = task.volume_nm3
    has_dna = task.n_dna > 0
    dna_mol = int(layout.dna_mol_indices[0]) if has_dna else -1
    med1_mols = layout.med1_mol_indices
    n_med1 = len(med1_mols)
    med1_slices = [(int(layout.starts[m]), int(layout.stops[m])) for m in med1_mols]

    u = mda.Universe(str(task.task_dir / "start.pdb"), str(task.task_dir / "output.dcd"))
    assert len(u.trajectory) == 5000, f"{task.task_id}: expected 5000 frames, got {len(u.trajectory)}"

    prod_set = set(SAMPLED_FRAMES)
    n_prod = len(SAMPLED_FRAMES)

    slists: dict[str, list[float]] = {k: [] for k in (
        "direct_lcc_frac", "free_chain_frac", "deg_MED1", "deg_MED1_per100res", "p_MM", "K_MM_nm3",
        "direct_lcc_1p0", "direct_lcc_1p4", "Rg_MED1_nm",
        "direct_n", "second_n", "third_plus_n", "indirect_n", "linked_n",
        "direct_frac", "second_frac", "third_plus_frac", "indirect_frac", "linked_frac",
        "MED1_all_d90", "MED1_linked_d90", "MED1_linked_res_frac",
        "dna_rg_nm", "dna_e2e_nm",
    )}
    block_recs: list[dict[str, float]] = []
    cnt_all = np.zeros(N_BINS + 1, dtype=np.float64)
    cnt_lnk = np.zeros(N_BINS + 1, dtype=np.float64)
    z1530_all = 0.0
    z1530_lnk = 0.0
    lnk_mat = np.zeros((n_prod, n_med1), dtype=bool)
    dir_mat = np.zeros((n_prod, n_med1), dtype=bool)

    prod_idx = 0
    for fi, frame in enumerate(ALL_FRAMES_5US):
        u.trajectory[frame - 1]
        raw_pos = u.atoms.positions.astype(np.float64) / 10.0
        assert np.all(np.isfinite(raw_pos)), f"Non-finite coordinates in {task.task_id} frame {frame}"
        pos = np.mod(raw_pos, L)
        pos[pos >= L] = 0.0
        edges = build_contact_edges(pos, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        lcc_f, free_f, deg_m, p_mm = direct_med1_stats(n_med1, med1_mols, edges)

        dir_f = lnk_f = d90_lnk = np.nan
        if has_dna:
            dists = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)
            m_lay = dists[med1_mols]
            d_n = int(np.sum(m_lay == 1))
            s_n = int(np.sum(m_lay == 2))
            t_n = int(np.sum(m_lay >= 3))
            i_n = s_n + t_n
            l_n = d_n + i_n
            dir_f = d_n / n_med1
            lnk_f = l_n / n_med1

        blk = min((frame - 1) // 1000, 4)
        block_recs.append({
            "block_idx": blk,
            "direct_lcc_frac": lcc_f,
            "free_chain_frac": free_f,
            "deg_MED1": deg_m,
            "direct_frac": dir_f,
            "linked_frac": lnk_f,
        })

        if frame not in prod_set:
            continue

        slists["direct_lcc_frac"].append(lcc_f)
        slists["free_chain_frac"].append(free_f)
        slists["deg_MED1"].append(deg_m)
        slists["deg_MED1_per100res"].append(deg_m / 15.81)
        slists["p_MM"].append(p_mm)
        slists["K_MM_nm3"].append(p_mm * V)

        # Cutoff sensitivity (1.0 & 1.4 nm) & single-chain Rg every 5th production frame (200 frames)
        if prod_idx % 5 == 0:
            e10 = build_contact_edges(pos, box, layout.atom_mol, 1.0)
            e14 = build_contact_edges(pos, box, layout.atom_mol, 1.4)
            slists["direct_lcc_1p0"].append(direct_med1_stats(n_med1, med1_mols, e10)[0])
            slists["direct_lcc_1p4"].append(direct_med1_stats(n_med1, med1_mols, e14)[0])
            slists["Rg_MED1_nm"].append(float(np.mean([unwrap_rg(pos[s:e], L) for s, e in med1_slices])))

        if has_dna:
            lnk_mat[prod_idx] = m_lay >= 1
            dir_mat[prod_idx] = m_lay == 1
            dna_pos = pos[layout.atom_is_dna]
            tree = cKDTree(dna_pos, boxsize=box)
            d_prot, _ = tree.query(pos[layout.atom_is_protein], k=1)
            lm = (dists[layout.atom_mol] >= 1)[layout.atom_is_protein]
            slists["direct_n"].append(float(d_n))
            slists["second_n"].append(float(s_n))
            slists["third_plus_n"].append(float(t_n))
            slists["indirect_n"].append(float(i_n))
            slists["linked_n"].append(float(l_n))
            slists["direct_frac"].append(dir_f)
            slists["second_frac"].append(s_n / n_med1)
            slists["third_plus_frac"].append(t_n / n_med1)
            slists["indirect_frac"].append(i_n / n_med1)
            slists["linked_frac"].append(lnk_f)
            slists["MED1_all_d90"].append(float(np.quantile(d_prot, 0.90)))
            slists["MED1_linked_d90"].append(float(np.quantile(d_prot[lm], 0.90)) if np.any(lm) else np.nan)
            slists["MED1_linked_res_frac"].append(float(np.mean(lm)))
            rg, e2e = dna_rg_e2e(dna_pos, L)
            slists["dna_rg_nm"].append(rg)
            slists["dna_e2e_nm"].append(e2e)

            ba = np.minimum(np.floor(d_prot).astype(np.int32), N_BINS)
            cnt_all += np.bincount(ba, minlength=N_BINS + 1)
            if np.any(lm):
                bl = np.minimum(np.floor(d_prot[lm]).astype(np.int32), N_BINS)
                cnt_lnk += np.bincount(bl, minlength=N_BINS + 1)
            zm = (d_prot >= 15.0) & (d_prot < 30.0)
            z1530_all += float(np.sum(zm))
            z1530_lnk += float(np.sum(zm & lm))

        prod_idx += 1

    conc_label = "141.70 mM" if "142mM" in task.system else "311.15 mM"
    dna_label = "+DNA" if has_dna else "-DNA"
    srow: dict[str, Any] = {
        "system": task.system,
        "conc_regime": conc_label,
        "dna_state": dna_label,
        "replicate": task.replicate,
        "box_nm": L,
    }
    for k, vals in slists.items():
        arr = np.asarray(vals, dtype=np.float64)
        v = arr[np.isfinite(arr)]
        srow[k] = float(v.mean()) if len(v) > 0 else np.nan
    srow["MED1_f_linked_15_30"] = (z1530_lnk / z1530_all) if (has_dna and z1530_all > 0) else np.nan

    bdf = pd.DataFrame(block_recs)
    brows = []
    for blk, sub in bdf.groupby("block_idx", sort=True):
        brows.append({
            "system": task.system,
            "conc_regime": conc_label,
            "dna_state": dna_label,
            "replicate": task.replicate,
            "block_idx": int(blk),
            "block_label": f"{int(blk)}-{int(blk)+1} us",
            "direct_lcc_frac": float(sub["direct_lcc_frac"].mean()),
            "free_chain_frac": float(sub["free_chain_frac"].mean()),
            "deg_MED1": float(sub["deg_MED1"].mean()),
            "direct_frac": float(sub["direct_frac"].dropna().mean()) if has_dna else np.nan,
            "linked_frac": float(sub["linked_frac"].dropna().mean()) if has_dna else np.nan,
        })

    rad_rows = []
    exch_rows = []
    if has_dna:
        for bi in range(N_BINS):
            rad_rows.append({
                "system": task.system,
                "conc_regime": conc_label,
                "replicate": task.replicate,
                "r_nm": float(BIN_CENTERS[bi]),
                "f_linked": (cnt_lnk[bi] / cnt_all[bi]) if cnt_all[bi] > 0 else np.nan,
            })
        for st_name, mat in (("DNA_linked", lnk_mat), ("direct_DNA", dir_mat)):
            exch_rows.append({
                "system": task.system,
                "conc_regime": conc_label,
                "replicate": task.replicate,
                "state": st_name,
                **exchange_stats(mat, stride_ns=4.0),
            })

    print(
        f"[DONE] {task.task_id:24s} ({conc_label}, {dna_label}) ({time.perf_counter()-t0:4.1f}s) | "
        f"LCC={srow['direct_lcc_frac']:.3f}, free={srow['free_chain_frac']:.3f}, deg={srow['deg_MED1']:.2f}, "
        f"lnk={srow['linked_frac']:.3f}, d90={srow['MED1_linked_d90']:.2f}",
        flush=True,
    )
    return {"scalar": srow, "blocks": brows, "radial": rad_rows, "exchange": exch_rows}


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
    tasks = load_orig_tasks(("M50O0", "M50O0D1")) + load_rev_tasks(("M50O0_142mM", "M50O0D1_142mM"))
    assert len(tasks) == 12, f"Expected 12 trajectories, got {len(tasks)}"
    print(f"Running 141.70 mM vs 311.15 mM pure-MED1 analysis across {len(tasks)} trajectories (12 workers)...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        res = list(pool.map(analyze_one, tasks))
    print(f"Completed all 12 trajectories in {time.perf_counter()-t0:.1f}s.", flush=True)

    rep = pd.DataFrame([r["scalar"] for r in res])
    vcols = [c for c in rep.columns if c not in ("system", "conc_regime", "dna_state", "replicate", "box_nm")]
    grp = summarize_group(rep, ["system", "conc_regime", "dna_state"], vcols)
    rep.to_csv(TABLES_DIR / "r2_3_pure_med1_by_replicate.csv", index=False)
    grp.to_csv(TABLES_DIR / "r2_3_pure_med1_group.csv", index=False)

    # Matched +DNA vs -DNA contrasts within each concentration regime
    crows = []
    for conc, minus_sys, plus_sys in (
        ("141.70 mM", "M50O0_142mM", "M50O0D1_142mM"),
        ("311.15 mM", "M50O0", "M50O0D1"),
    ):
        mdf = rep[rep["system"] == minus_sys].set_index("replicate")
        pdf = rep[rep["system"] == plus_sys].set_index("replicate")
        reps = sorted(set(mdf.index) & set(pdf.index))
        for m in ("direct_lcc_frac", "direct_lcc_1p0", "direct_lcc_1p4", "free_chain_frac", "deg_MED1", "deg_MED1_per100res", "p_MM", "K_MM_nm3", "Rg_MED1_nm"):
            mv = mdf.loc[reps, m].to_numpy(float)
            pv = pdf.loc[reps, m].to_numpy(float)
            d = pv - mv
            pct = 100.0 * d / mv
            crows.append({
                "conc_regime": conc, "metric": m,
                "minus_mean": float(mv.mean()), "minus_sd": float(mv.std(ddof=1)),
                "plus_mean": float(pv.mean()), "plus_sd": float(pv.std(ddof=1)),
                "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                "pct_mean": float(pct.mean()), "pct_sd": float(pct.std(ddof=1)),
            })
    pd.DataFrame(crows).to_csv(TABLES_DIR / "r2_3_pure_med1_dna_contrasts.csv", index=False)

    b_rep = pd.DataFrame([x for r in res for x in r["blocks"]])
    b_grp = summarize_group(b_rep, ["system", "conc_regime", "dna_state", "block_idx", "block_label"],
                            ["direct_lcc_frac", "free_chain_frac", "deg_MED1", "direct_frac", "linked_frac"])
    b_grp.to_csv(TABLES_DIR / "r2_3_pure_med1_blocks_1us_group.csv", index=False)

    r_rep = pd.DataFrame([x for r in res for x in r["radial"]])
    r_grp = summarize_group(r_rep, ["system", "conc_regime", "r_nm"], ["f_linked"])
    r_grp.to_csv(TABLES_DIR / "r2_3_pure_med1_f_linked_radial_group.csv", index=False)

    e_rep = pd.DataFrame([x for r in res for x in r["exchange"]])
    e_grp = summarize_group(e_rep, ["system", "conc_regime", "state"],
                            ["trans_4ns", "trans_20ns", "frac_visited_both", "frac_always_in", "frac_never_in", "mean_dwell_ns"])
    e_grp.to_csv(TABLES_DIR / "r2_3_pure_med1_exchange_group.csv", index=False)

    print(f"Saved all 142 mM pure-MED1 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

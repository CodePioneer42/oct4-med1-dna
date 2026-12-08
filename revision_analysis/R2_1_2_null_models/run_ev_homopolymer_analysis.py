#!/usr/bin/env python3
"""Analyze the 4 parameter-free purely repulsive excluded-volume homopolymer MD trajectories (*_ev).

Zero free parameters: eps = 0.0 kJ/mol, q = 0 (retaining only MOFF harmonic bonds, 1-2 exclusions,
and mean r^-12 short-range repulsion alpha_bar = 2.32486e-3 kJ/mol*nm^12). Strictly single-phase
at all chain lengths.

Computes exact Fig 1C, Fig 1D, and Fig S3 observables at 1.2 nm (plus 1.0 and 1.4 nm sensitivity)
across 1,500 ns (4-ns stride), 0.5-us convergence blocks (0.0-0.5, 0.5-1.0, 1.0-1.5 us),
production summaries (0.5-1.5 us with 4x 0.25-us block SD), and direct comparison against MOFF MD
including dynamic enrichment E_ij^EV = p_ij^MOFF / p_ij^EV and heterotypic selectivity alpha_OM^EV.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path("/home/tjh/TJH/JCIM_revising")
SIM_WORK = ROOT / "revision_simulations" / "tasks" / "work"
OUT_DIR = ROOT / "revision_analysis" / "R2_1_2_null_models"
TABLES_DIR = OUT_DIR / "tables"
ORIG_MD_GROUP = TABLES_DIR / "r2_1_2_null_models_group.csv"

EV_SYSTEMS = [
    ("M0O100_ev", "M0O100", 0),
    ("M10O90_ev", "M10O90", 10),
    ("M25O75_ev", "M25O75", 25),
    ("M50O50_ev", "M50O50", 50),
]

STRIDE_FRAMES = 4  # 4 ns stride, matching main manuscript analysis
CUTOFFS_NM = (1.0, 1.2, 1.4)
PRIMARY_CUTOFF = 1.2


def load_chain_layout(mol_map_path: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    df = pd.read_csv(mol_map_path, sep="\t")
    n_atoms = int(df["particle_stop_exclusive"].max())
    atom_chain = np.empty(n_atoms, dtype=np.int32)
    chain_is_med1 = np.empty(len(df), dtype=bool)
    slices: list[tuple[int, int, str]] = []
    for cid, row in enumerate(df.itertuples(index=False)):
        s = int(row.particle_start)
        e = int(row.particle_stop_exclusive)
        mtype = str(row.molecule_type)
        atom_chain[s:e] = cid
        chain_is_med1[cid] = (mtype == "MED1")
        slices.append((s, e, mtype))
    return atom_chain, chain_is_med1, slices


def compute_chain_rg_nm(coords_nm: np.ndarray, slices: list[tuple[int, int, str]], box_nm: float) -> tuple[float, float]:
    rg_m, rg_o = [], []
    for s, e, mtype in slices:
        c = coords_nm[s:e]
        diffs = np.diff(c, axis=0)
        diffs -= np.round(diffs / box_nm) * box_nm
        unwrapped = np.empty_like(c)
        unwrapped[0] = c[0]
        unwrapped[1:] = c[0] + np.cumsum(diffs, axis=0)
        com = unwrapped.mean(axis=0)
        rg = float(np.sqrt(np.mean(np.sum((unwrapped - com) ** 2, axis=1))))
        if mtype == "MED1":
            rg_m.append(rg)
        else:
            rg_o.append(rg)
    return (
        float(np.mean(rg_m)) if rg_m else np.nan,
        float(np.mean(rg_o)) if rg_o else np.nan,
    )


def analyze_frame_contacts(
    coords_nm: np.ndarray,
    box_nm: float,
    atom_chain: np.ndarray,
    chain_is_med1: np.ndarray,
    cutoff_nm: float,
) -> dict[str, float]:
    n_chains = len(chain_is_med1)
    n_med1 = int(chain_is_med1.sum())
    n_oct4 = int(n_chains - n_med1)

    wrapped = np.mod(coords_nm, box_nm)
    wrapped[wrapped >= box_nm] = 0.0
    tree = cKDTree(wrapped, boxsize=box_nm)
    pairs = tree.query_pairs(r=cutoff_nm, output_type="ndarray")

    if len(pairs) == 0:
        edges_u = np.empty(0, dtype=np.int32)
        edges_v = np.empty(0, dtype=np.int32)
    else:
        c0 = atom_chain[pairs[:, 0]]
        c1 = atom_chain[pairs[:, 1]]
        inter = c0 != c1
        c0, c1 = c0[inter], c1[inter]
        u = np.minimum(c0, c1).astype(np.int64)
        v = np.maximum(c0, c1).astype(np.int64)
        if len(u) == 0:
            edges_u = np.empty(0, dtype=np.int32)
            edges_v = np.empty(0, dtype=np.int32)
        else:
            uniq = np.unique(u * n_chains + v)
            edges_u = (uniq // n_chains).astype(np.int32)
            edges_v = (uniq % n_chains).astype(np.int32)

    n_edges = len(edges_u)
    if n_edges > 0:
        rows = np.concatenate([edges_u, edges_v])
        cols = np.concatenate([edges_v, edges_u])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_chains, n_chains))
        _, labels = connected_components(adj, directed=False)
        lcc_frac = float(np.bincount(labels).max()) / n_chains
        deg = np.bincount(rows, minlength=n_chains)
        u_m = chain_is_med1[edges_u]
        v_m = chain_is_med1[edges_v]
        n_mm = int(np.sum(u_m & v_m))
        n_oo = int(np.sum((~u_m) & (~v_m)))
        n_om = int(np.sum(u_m ^ v_m))
    else:
        lcc_frac = 1.0 / n_chains
        deg = np.zeros(n_chains, dtype=np.int64)
        n_mm = n_oo = n_om = 0

    free_frac = float(np.sum(deg == 0)) / n_chains
    p_oo = n_oo / (n_oct4 * (n_oct4 - 1) / 2.0) if n_oct4 >= 2 else np.nan
    p_mm = n_mm / (n_med1 * (n_med1 - 1) / 2.0) if n_med1 >= 2 else np.nan
    p_om = n_om / (n_oct4 * n_med1) if (n_oct4 >= 1 and n_med1 >= 1) else np.nan

    k_m_to_o = (p_om * n_oct4) if (n_med1 >= 1 and n_oct4 >= 1) else (0.0 if n_med1 >= 1 else np.nan)
    k_m_to_m = (p_mm * (n_med1 - 1)) if n_med1 >= 2 else (0.0 if n_med1 == 1 else np.nan)
    k_o_to_o = (p_oo * (n_oct4 - 1)) if n_oct4 >= 2 else (0.0 if n_oct4 == 1 else np.nan)
    k_o_to_m = (p_om * n_med1) if (n_oct4 >= 1 and n_med1 >= 1) else (0.0 if n_oct4 >= 1 else np.nan)

    return {
        "n_edges": float(n_edges),
        "LCC": lcc_frac,
        "free_frac": free_frac,
        "deg_MED1": float(deg[chain_is_med1].mean()) if n_med1 > 0 else np.nan,
        "deg_OCT4": float(deg[~chain_is_med1].mean()) if n_oct4 > 0 else np.nan,
        "p_OO": p_oo,
        "p_OM": p_om,
        "p_MM": p_mm,
        "k_M_to_O": k_m_to_o,
        "k_M_to_M": k_m_to_m,
        "k_O_to_O": k_o_to_o,
        "k_O_to_M": k_o_to_m,
    }


def analyze_system(spec: tuple[str, str, int]) -> tuple[pd.DataFrame, list[dict]]:
    task_name, matched_moff, med1_pct = spec
    task_dir = SIM_WORK / task_name
    meta = json.loads((task_dir / "run_metadata.json").read_text())
    box_nm = float(meta["exclusion_audit"]["box_nm"][0])
    atom_chain, chain_is_med1, slices = load_chain_layout(task_dir / "molecule_map.tsv")

    u = mda.Universe(str(task_dir / "start.pdb"), str(task_dir / "output.dcd"))
    n_total = len(u.trajectory)
    t0 = time.time()
    rows = []
    for k, fi in enumerate(range(0, n_total, STRIDE_FRAMES)):
        u.trajectory[fi]
        coords_nm = u.atoms.positions.astype(np.float64) / 10.0
        time_ns = float(fi + 1)
        rg_m, rg_o = compute_chain_rg_nm(coords_nm, slices, box_nm) if (k % 5 == 0) else (np.nan, np.nan)
        res12 = analyze_frame_contacts(coords_nm, box_nm, atom_chain, chain_is_med1, PRIMARY_CUTOFF)
        rows.append({
            "task": task_name,
            "matched_moff": matched_moff,
            "med1_pct": med1_pct,
            "box_nm": box_nm,
            "frame_idx": fi,
            "time_ns": time_ns,
            "cutoff_nm": PRIMARY_CUTOFF,
            "Rg_MED1_nm": rg_m,
            "Rg_OCT4_nm": rg_o,
            **res12,
        })
        if time_ns > 500.0:
            for c_alt in (1.0, 1.4):
                res_alt = analyze_frame_contacts(coords_nm, box_nm, atom_chain, chain_is_med1, c_alt)
                rows.append({
                    "task": task_name,
                    "matched_moff": matched_moff,
                    "med1_pct": med1_pct,
                    "box_nm": box_nm,
                    "frame_idx": fi,
                    "time_ns": time_ns,
                    "cutoff_nm": c_alt,
                    "Rg_MED1_nm": np.nan,
                    "Rg_OCT4_nm": np.nan,
                    **res_alt,
                })
    print(f"[{task_name}] n_frames={n_total}, box={box_nm:.3f} nm, done in {time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df12 = df[np.isclose(df["cutoff_nm"], PRIMARY_CUTOFF)]
    blocks = []
    for b0, b1 in [(0, 500), (500, 1000), (1000, 1500)]:
        sub = df12[(df12["time_ns"] > b0) & (df12["time_ns"] <= b1)]
        blocks.append({
            "task": task_name,
            "matched_moff": matched_moff,
            "med1_pct": med1_pct,
            "window": f"{b0/1000:.1f}-{b1/1000:.1f} us",
            "n_frames": len(sub),
            "LCC_mean": float(sub["LCC"].mean()),
            "free_mean": float(sub["free_frac"].mean()),
            "deg_MED1_mean": float(sub["deg_MED1"].mean()),
            "deg_OCT4_mean": float(sub["deg_OCT4"].mean()),
            "k_M_to_O_mean": float(sub["k_M_to_O"].mean()),
            "k_M_to_M_mean": float(sub["k_M_to_M"].mean()),
            "k_O_to_O_mean": float(sub["k_O_to_O"].mean()),
            "k_O_to_M_mean": float(sub["k_O_to_M"].mean()),
            "Rg_MED1_nm": float(sub["Rg_MED1_nm"].dropna().mean()) if sub["Rg_MED1_nm"].notna().any() else np.nan,
            "Rg_OCT4_nm": float(sub["Rg_OCT4_nm"].dropna().mean()) if sub["Rg_OCT4_nm"].notna().any() else np.nan,
        })
    return df, blocks


def summarize_production(df_all: pd.DataFrame, t_min_ns: float = 500.0) -> pd.DataFrame:
    """Summarize 0.5-1.5 us production window with 4x 0.25-us block SD."""
    records = []
    edges = [500.0, 750.0, 1000.0, 1250.0, 1500.5]
    metrics = [
        "n_edges", "LCC", "free_frac", "deg_MED1", "deg_OCT4",
        "p_OO", "p_OM", "p_MM", "k_M_to_O", "k_M_to_M", "k_O_to_O", "k_O_to_M",
    ]
    for task_name, matched_moff, med1_pct in EV_SYSTEMS:
        for cutoff in CUTOFFS_NM:
            sub = df_all[
                (df_all["task"] == task_name)
                & np.isclose(df_all["cutoff_nm"], cutoff)
                & (df_all["time_ns"] > t_min_ns)
            ].copy()
            sub["block"] = pd.cut(sub["time_ns"], bins=edges, labels=False)
            bmeans = sub.groupby("block", observed=True)[metrics].mean()
            rec = {
                "task": task_name,
                "matched_moff": matched_moff,
                "med1_pct": med1_pct,
                "box_nm": float(sub["box_nm"].iloc[0]),
                "window": f"{t_min_ns/1000:.1f}-1.5 us",
                "cutoff_nm": cutoff,
                "n_frames": len(sub),
                "n_blocks": len(bmeans),
                "Rg_MED1_nm": float(sub["Rg_MED1_nm"].dropna().mean()) if sub["Rg_MED1_nm"].notna().any() else np.nan,
                "Rg_OCT4_nm": float(sub["Rg_OCT4_nm"].dropna().mean()) if sub["Rg_OCT4_nm"].notna().any() else np.nan,
            }
            for m in metrics:
                rec[f"{m}_mean"] = float(sub[m].mean())
                rec[f"{m}_frame_sd"] = float(sub[m].std(ddof=1)) if sub[m].notna().sum() >= 2 else np.nan
                rec[f"{m}_block_sd"] = float(bmeans[m].std(ddof=1)) if bmeans[m].notna().sum() >= 2 else np.nan
            records.append(rec)
    return pd.DataFrame(records)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(analyze_system, EV_SYSTEMS))

    df_all = pd.concat([r[0] for r in results], ignore_index=True)
    df_blocks = pd.DataFrame([b for r in results for b in r[1]])
    df_prod = summarize_production(df_all, t_min_ns=500.0)

    df_all.to_csv(TABLES_DIR / "ev_homopolymer_framewise.csv", index=False)
    df_blocks.to_csv(TABLES_DIR / "ev_homopolymer_0p5us_blocks.csv", index=False)
    df_prod.to_csv(TABLES_DIR / "ev_homopolymer_production_summary.csv", index=False)

    print("\n=== EV HOMOPOLYMER 0.5-us BLOCK CONVERGENCE (1.2 nm) ===")
    print(
        df_blocks[
            ["task", "window", "LCC_mean", "free_mean", "deg_MED1_mean", "deg_OCT4_mean",
             "k_M_to_O_mean", "k_M_to_M_mean", "Rg_MED1_nm", "Rg_OCT4_nm"]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    moff = pd.read_csv(ORIG_MD_GROUP).set_index("system")
    # Load canonical MOFF free-chain fraction from balanced_cluster_group if available
    clust_path = Path("/home/tjh/TJH/paper_analysis/outputs/tables/balanced_cluster_group.csv")
    if not clust_path.exists():
        clust_path = ROOT / "figure_scripts" / "outputs" / "tables" / "balanced_cluster_group.csv"
    moff_free = {}
    if clust_path.exists():
        cg = pd.read_csv(clust_path)
        cg12 = cg[np.isclose(cg["cutoff_nm"], 1.2)].set_index("system")
        for _, sys_name, _ in EV_SYSTEMS:
            if sys_name in cg12.index:
                moff_free[sys_name] = float(cg12.loc[sys_name, "monomer_fraction_mean"])

    e12 = df_prod[np.isclose(df_prod["cutoff_nm"], 1.2)].set_index("matched_moff")
    comp_rows = []
    for _, sys_name, pct in EV_SYSTEMS:
        e = e12.loc[sys_name]
        m = moff.loc[sys_name]
        n_m = pct
        n_o = 100 - pct
        p_oo_m = m["k_O_to_O_MD_mean"] / (n_o - 1) if n_o >= 2 else np.nan
        p_om_m = m["k_M_to_O_MD_mean"] / n_o if (n_m >= 1 and n_o >= 1) else np.nan
        p_mm_m = m["k_M_to_M_MD_mean"] / (n_m - 1) if n_m >= 2 else np.nan
        e_oo = p_oo_m / e["p_OO_mean"] if np.isfinite(e["p_OO_mean"]) and e["p_OO_mean"] > 0 else np.nan
        e_om = p_om_m / e["p_OM_mean"] if np.isfinite(e["p_OM_mean"]) and e["p_OM_mean"] > 0 else np.nan
        e_mm = p_mm_m / e["p_MM_mean"] if np.isfinite(e["p_MM_mean"]) and e["p_MM_mean"] > 0 else np.nan
        alpha_ev = e_om / np.sqrt(e_oo * e_mm) if all(np.isfinite([e_oo, e_om, e_mm])) else np.nan
        comp_rows.append({
            "pct": pct,
            "LCC_MOFF": m["LCC_MD_mean"],
            "LCC_MOFF_sd": m["LCC_MD_sd"],
            "LCC_EV": e["LCC_mean"],
            "LCC_EV_bsd": e["LCC_block_sd"],
            "free_MOFF": moff_free.get(sys_name, np.nan),
            "free_EV": e["free_frac_mean"],
            "free_EV_bsd": e["free_frac_block_sd"],
            "degM_MOFF": m["deg_MED1_MD_mean"],
            "degM_EV": e["deg_MED1_mean"],
            "degM_EV_bsd": e["deg_MED1_block_sd"],
            "degO_MOFF": m["deg_OCT4_MD_mean"],
            "degO_EV": e["deg_OCT4_mean"],
            "degO_EV_bsd": e["deg_OCT4_block_sd"],
            "M->O_MOFF": m["k_M_to_O_MD_mean"],
            "M->O_EV": e["k_M_to_O_mean"],
            "M->M_MOFF": m["k_M_to_M_MD_mean"],
            "M->M_EV": e["k_M_to_M_mean"],
            "O->O_MOFF": m["k_O_to_O_MD_mean"],
            "O->O_EV": e["k_O_to_O_mean"],
            "O->M_MOFF": m["k_O_to_M_MD_mean"],
            "O->M_EV": e["k_O_to_M_mean"],
            "E_OO_EV": e_oo,
            "E_OM_EV": e_om,
            "E_MM_EV": e_mm,
            "alpha_OM_EV": alpha_ev,
            "RgM_MOFF": m["Rg_MED1_nm_mean"],
            "RgM_EV": e["Rg_MED1_nm"],
            "RgO_MOFF": m["Rg_OCT4_nm_mean"],
            "RgO_EV": e["Rg_OCT4_nm"],
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(TABLES_DIR / "ev_homopolymer_vs_moff_comparison.csv", index=False)
    print("\n=== EV HOMOPOLYMER (0.5-1.5 us, 1.2 nm) vs. MOFF MD (1.0-5.0 us, 1.2 nm) ===")
    print(df_comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

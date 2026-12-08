#!/usr/bin/env python3
"""Compare DNA-neighborhood layers, fragment-resolved binding, spatial reach d90,
radial f_linked(r), and DNA conformation across:
  - Full:          M10O90D1         (10 intact MED1, +31e)
  - Split-2(807):  M10O90D1-S2      (10x [1-807 (+1.25e)] + 10x [808-1581 (+29.75e)])
  - Split-2(1171): M10O90D1-S2_c1171 (10x [1-1171 (+8.0e)] + 10x [1172-1581 (+23.0e)])

All 9 trajectories (n = 3 each) analyzed on the canonical 1,000 production frames
(1.001-4.997 us, 4 ns stride, 1.2 nm cutoff). Fast (~25 s on 9 workers).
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
R1_4_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_4_DIR / "tables"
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

RADIAL_MAX_NM = 40.0
N_BINS = 40
BIN_CENTERS = np.arange(N_BINS, dtype=np.float64) + 0.5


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


def direct_lcc(n_prot: int, prot_mols: np.ndarray, edges: np.ndarray) -> float:
    imap = {int(m): i for i, m in enumerate(prot_mols)}
    adj: list[list[int]] = [[] for _ in range(n_prot)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui in imap and vi in imap:
            a, b = imap[ui], imap[vi]
            adj[a].append(b)
            adj[b].append(a)
    vis = [False] * n_prot
    best = 0
    for i in range(n_prot):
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
    return best / n_prot


def analyze_one(task: TaskSpec) -> dict[str, Any]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    L = task.box_nm[0]
    box = task.box_nm
    dna_mol = int(layout.dna_mol_indices[0])
    n_prot = len(layout.protein_mol_indices)
    n_oct4 = len(layout.oct4_mol_indices)
    n_med1 = len(layout.med1_mol_indices)

    # Identify N-term (fragment 1) vs C-term (fragment 2) MED1 molecules via molecule_map.tsv
    mm_df = pd.read_csv(task.task_dir / "molecule_map.tsv", sep="\t")
    med1_f1_mols = []
    med1_f2_mols = []
    if task.med1_fragments == 2:
        for mid in layout.med1_mol_indices:
            row = mm_df.iloc[int(mid)]
            if "fragment" in mm_df.columns:
                fi = int(row["fragment"])
            elif "fragment_index" in mm_df.columns:
                fi = int(row["fragment_index"])
            elif "residue_start" in mm_df.columns:
                fi = 1 if int(row["residue_start"]) == 1 else 2
            else:
                raise KeyError(f"Cannot identify fragment index in {task.task_dir / 'molecule_map.tsv'}")
            if fi == 1:
                med1_f1_mols.append(int(mid))
            else:
                med1_f2_mols.append(int(mid))
    med1_f1_arr = np.asarray(med1_f1_mols, dtype=np.int32)
    med1_f2_arr = np.asarray(med1_f2_mols, dtype=np.int32)

    u = mda.Universe(str(task.task_dir / "start.pdb"), str(task.task_dir / "output.dcd"))
    assert len(u.trajectory) == 5000, f"{task.task_id}: expected 5000 frames, got {len(u.trajectory)}"
    prot_is_o = layout.atom_is_oct4[layout.atom_is_protein]
    prot_is_m = layout.atom_is_med1[layout.atom_is_protein]

    cnt_all = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    cnt_lnk = {sp: np.zeros(N_BINS + 1, dtype=np.float64) for sp in ("ALL", "OCT4", "MED1")}
    z1530_all = {sp: 0.0 for sp in ("ALL", "OCT4", "MED1")}
    z1530_lnk = {sp: 0.0 for sp in ("ALL", "OCT4", "MED1")}

    slists: dict[str, list[float]] = {k: [] for k in (
        "direct_lcc_frac",
        "direct_all_n", "second_all_n", "third_plus_all_n", "indirect_all_n", "linked_all_n",
        "direct_all_frac", "second_all_frac", "third_plus_all_frac", "indirect_all_frac", "linked_all_frac",
        "direct_OCT4_n", "indirect_OCT4_n", "linked_OCT4_n", "oct4_indirect_share",
        "direct_MED1_n", "indirect_MED1_n", "linked_MED1_n", "linked_MED1_frac",
        "parent_med1_direct_n", "parent_med1_linked_n",
        "frag1_direct_n", "frag1_linked_n", "frag2_direct_n", "frag2_linked_n",
        "ALL_all_d90", "ALL_linked_d90", "ALL_linked_res_frac",
        "OCT4_all_d90", "OCT4_linked_d90",
        "MED1_all_d90", "MED1_linked_d90",
        "dna_rg_nm", "dna_e2e_nm",
    )}

    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        pos = np.mod(u.atoms.positions.astype(np.float64) / 10.0, L)
        edges = build_contact_edges(pos, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        dists = dna_shortest_path_layers(layout.n_molecules, edges, dna_mol)

        p_lay = dists[layout.protein_mol_indices]
        o_lay = dists[layout.oct4_mol_indices]
        m_lay = dists[layout.med1_mol_indices]

        d_n = int(np.sum(p_lay == 1))
        s_n = int(np.sum(p_lay == 2))
        t_n = int(np.sum(p_lay >= 3))
        i_n = s_n + t_n
        l_n = d_n + i_n

        o_d = int(np.sum(o_lay == 1))
        o_i = int(np.sum(o_lay >= 2))
        o_l = o_d + o_i
        m_d = int(np.sum(m_lay == 1))
        m_i = int(np.sum(m_lay >= 2))
        m_l = m_d + m_i

        p_dir = len({int(layout.parent_med1[m]) for m, ly in zip(layout.med1_mol_indices, m_lay) if ly == 1})
        p_lnk = len({int(layout.parent_med1[m]) for m, ly in zip(layout.med1_mol_indices, m_lay) if ly >= 1})

        if len(med1_f1_arr) > 0:
            f1_l = dists[med1_f1_arr]
            f2_l = dists[med1_f2_arr]
            slists["frag1_direct_n"].append(float(np.sum(f1_l == 1)))
            slists["frag1_linked_n"].append(float(np.sum(f1_l >= 1)))
            slists["frag2_direct_n"].append(float(np.sum(f2_l == 1)))
            slists["frag2_linked_n"].append(float(np.sum(f2_l >= 1)))
        else:
            for k in ("frag1_direct_n", "frag1_linked_n", "frag2_direct_n", "frag2_linked_n"):
                slists[k].append(np.nan)

        dna_pos = pos[layout.atom_is_dna]
        tree = cKDTree(dna_pos, boxsize=box)
        d_prot, _ = tree.query(pos[layout.atom_is_protein], k=1)
        lm_all = (dists[layout.atom_mol] >= 1)[layout.atom_is_protein]

        for sp, sm in (("ALL", np.ones_like(prot_is_o)), ("OCT4", prot_is_o), ("MED1", prot_is_m)):
            ds = d_prot[sm]
            lm = lm_all[sm]
            slists[f"{sp}_all_d90"].append(float(np.quantile(ds, 0.90)))
            slists[f"{sp}_linked_d90"].append(float(np.quantile(ds[lm], 0.90)) if np.any(lm) else np.nan)
            if sp == "ALL":
                slists["ALL_linked_res_frac"].append(float(np.mean(lm)))
            ba = np.minimum(np.floor(ds).astype(np.int32), N_BINS)
            cnt_all[sp] += np.bincount(ba, minlength=N_BINS + 1)
            if np.any(lm):
                bl = np.minimum(np.floor(ds[lm]).astype(np.int32), N_BINS)
                cnt_lnk[sp] += np.bincount(bl, minlength=N_BINS + 1)
            zm = (ds >= 15.0) & (ds < 30.0)
            z1530_all[sp] += float(np.sum(zm))
            z1530_lnk[sp] += float(np.sum(zm & lm))

        rg, e2e = dna_rg_e2e(dna_pos, L)
        slists["direct_lcc_frac"].append(direct_lcc(n_prot, layout.protein_mol_indices, edges))
        slists["direct_all_n"].append(float(d_n))
        slists["second_all_n"].append(float(s_n))
        slists["third_plus_all_n"].append(float(t_n))
        slists["indirect_all_n"].append(float(i_n))
        slists["linked_all_n"].append(float(l_n))
        slists["direct_all_frac"].append(d_n / n_prot)
        slists["second_all_frac"].append(s_n / n_prot)
        slists["third_plus_all_frac"].append(t_n / n_prot)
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
        slists["parent_med1_direct_n"].append(float(p_dir))
        slists["parent_med1_linked_n"].append(float(p_lnk))
        slists["dna_rg_nm"].append(rg)
        slists["dna_e2e_nm"].append(e2e)

    srow: dict[str, Any] = {"system": task.system, "replicate": task.replicate}
    for k, vals in slists.items():
        arr = np.asarray(vals, dtype=np.float64)
        v = arr[np.isfinite(arr)]
        srow[k] = float(v.mean()) if len(v) > 0 else np.nan
    for sp in ("ALL", "OCT4", "MED1"):
        srow[f"{sp}_f_linked_15_30"] = z1530_lnk[sp] / z1530_all[sp] if z1530_all[sp] > 0 else np.nan

    rad_rows = []
    for sp in ("ALL", "OCT4", "MED1"):
        for bi in range(N_BINS):
            fl = cnt_lnk[sp][bi] / cnt_all[sp][bi] if cnt_all[sp][bi] > 0 else np.nan
            rad_rows.append({
                "system": task.system,
                "replicate": task.replicate,
                "species": sp,
                "r_nm": float(BIN_CENTERS[bi]),
                "f_linked": fl,
            })

    print(
        f"[DONE] {task.task_id:24s} ({time.perf_counter()-t0:4.1f}s) | "
        f"dir={srow['direct_all_n']:.1f}, ind={srow['indirect_all_n']:.1f}, "
        f"d90_all={srow['ALL_linked_d90']:.2f}, d90_O={srow['OCT4_linked_d90']:.2f}, d90_M={srow['MED1_linked_d90']:.2f}",
        flush=True,
    )
    return {"scalar": srow, "radial": rad_rows}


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
    tasks = load_orig_tasks(("M10O90D1", "M10O90D1-S2")) + load_rev_tasks(("M10O90D1-S2_c518", "M10O90D1-S2_c1171"))
    assert len(tasks) == 12, len(tasks)
    with ProcessPoolExecutor(max_workers=12) as pool:
        res = list(pool.map(analyze_one, tasks))

    rep = pd.DataFrame([r["scalar"] for r in res])
    vcols = [c for c in rep.columns if c not in ("system", "replicate")]
    grp = summarize_group(rep, ["system"], vcols)
    rep.to_csv(TABLES_DIR / "r1_4_c1171_layers_reach_by_replicate.csv", index=False)
    grp.to_csv(TABLES_DIR / "r1_4_c1171_layers_reach_group.csv", index=False)

    rad_rep = pd.DataFrame([x for r in res for x in r["radial"]])
    rad_grp = summarize_group(rad_rep, ["system", "species", "r_nm"], ["f_linked"])
    rad_grp.to_csv(TABLES_DIR / "r1_4_c1171_f_linked_radial_group.csv", index=False)

    # Contrasts vs Full
    crows = []
    f_df = rep[rep["system"] == "M10O90D1"].set_index("replicate")
    for ssys in ("M10O90D1-S2_c518", "M10O90D1-S2", "M10O90D1-S2_c1171"):
        s_df = rep[rep["system"] == ssys].set_index("replicate")
        reps = sorted(set(f_df.index) & set(s_df.index))
        for m in vcols:
            fv = f_df.loc[reps, m].to_numpy(float)
            sv = s_df.loc[reps, m].to_numpy(float)
            if not (np.all(np.isfinite(fv)) and np.all(np.isfinite(sv))):
                continue
            d = sv - fv
            p = 100.0 * d / fv
            crows.append({
                "split_system": ssys, "metric": m,
                "full_mean": float(fv.mean()), "full_sd": float(fv.std(ddof=1)),
                "split_mean": float(sv.mean()), "split_sd": float(sv.std(ddof=1)),
                "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                "pct_mean": float(p.mean()), "pct_sd": float(p.std(ddof=1)),
            })
    pd.DataFrame(crows).to_csv(TABLES_DIR / "r1_4_c1171_layers_reach_contrasts.csv", index=False)
    print(f"Saved c1171 layer & reach tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

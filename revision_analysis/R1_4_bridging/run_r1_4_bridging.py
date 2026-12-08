#!/usr/bin/env python3
"""R1.4 Analysis: Direct quantification of MED1 cross-cluster OCT4 bridging.

Directly addresses Reviewer 1 Comment 1.4:
  "For example, the authors could quantify how many otherwise disconnected OCT4
   clusters are contacted by an individual MED1 chain and compare this quantity
   between Full and Split. This would distinguish bridging between clusters from
   additional contacts within an existing cluster."

Evaluates on the canonical 1,000 production frames (1001..4997, n=3) across:
  - 10% MED1 + DNA: Full (M10O90D1) vs Split-2 (M10O90D1-S2)
  - 10% MED1 - DNA: Full (M10O90) vs Split-2 (M10O90-S2)
  - 20% MED1 context: M20O80D1 and M20O80
  (plus optional --include-c1171 once M10O90D1-S2_c1171 completes on GPU!)

Quantifies under BOTH OCT4-cluster definitions (size >= 1 all disconnected OCT4
components, and size >= 2 multi-chain OCT4 clusters only):
  1. Distinct OCT4 components contacted per physical MED1 chain/fragment (and per
     OCT4-contacting MED1 chain/fragment).
  2. Fraction of MED1 chains/fragments bridging >=2 (and >=3) distinct OCT4 components.
  3. Bridged component pairs per MED1 chain: sum C(m, 2), and system-wide unique
     disconnected OCT4-component pairs bridged per frame.
  4. Contact decomposition: inter-cluster unique-cluster contacts vs redundant
     intra-cluster contacts (k_oct - m), plus co-contacted OCT4 pair decomposition
     into cross-cluster bridged pairs vs same-cluster pairs.
  5. Parent-collapsed Split-2 control (grouping sibling fragments back to parent MED1)
     to separate covalent topology severance from coordinate redistribution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time
from typing import Any

import MDAnalysis as mda
import numpy as np
import pandas as pd

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
R1_4_DIR = Path(__file__).resolve().parent
TABLES_DIR = R1_4_DIR / "tables"
sys.path.insert(0, str(ANALYSIS_ROOT / "common"))

from trajectory_io import (
    PRIMARY_CUTOFF_NM,
    REV_PACKAGE_ROOT,
    SAMPLED_FRAMES,
    TaskSpec,
    build_contact_edges,
    load_molecule_layout,
    load_orig_tasks,
)


TARGET_ORIG_SYSTEMS = (
    "M10O90D1",
    "M10O90D1-S2",
    "M10O90",
    "M10O90-S2",
    "M20O80D1",
    "M20O80",
)


def load_alt_cut_tasks(systems: tuple[str, ...] = ("M10O90D1-S2_c518", "M10O90D1-S2_c1171")) -> list[TaskSpec]:
    manifest = REV_PACKAGE_ROOT / "task_manifest.tsv"
    target_set = set(systems)
    tasks: list[TaskSpec] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["system"] not in target_set:
                continue
            tdir = REV_PACKAGE_ROOT / "tasks" / row["task_id"]
            if not (tdir / "DONE").exists():
                continue
            tasks.append(
                TaskSpec(
                    task_id=row["task_id"],
                    system=row["system"],
                    replicate=row["replicate"],
                    n_med1=int(row["n_med1"]),
                    n_oct4=int(row["n_oct4"]),
                    n_dna=int(row["n_dna"]),
                    med1_fragments=int(row["med1_fragments"]),
                    box_nm=(float(row["box_a_nm"]), float(row["box_b_nm"]), float(row["box_c_nm"])),
                    salt_mM=float(row["salt_mM"]),
                    task_dir=tdir,
                )
            )
    return tasks


def oct4_only_components(
    oct4_mols: np.ndarray, edges: np.ndarray
) -> tuple[dict[int, int], list[int]]:
    """Connected components of the OCT4-only direct contact graph.

    Returns:
      mol_to_comp: mapping from global OCT4 molecule index -> component id (0..C-1)
      comp_sizes: list of component sizes
    """
    n_oct = len(oct4_mols)
    idx_map = {int(m): i for i, m in enumerate(oct4_mols)}
    adj: list[list[int]] = [[] for _ in range(n_oct)]
    for u, v in edges:
        ui = idx_map.get(int(u))
        vi = idx_map.get(int(v))
        if ui is not None and vi is not None:
            adj[ui].append(vi)
            adj[vi].append(ui)

    comp_id = [-1] * n_oct
    comp_sizes: list[int] = []
    for i in range(n_oct):
        if comp_id[i] != -1:
            continue
        cid = len(comp_sizes)
        stack = [i]
        comp_id[i] = cid
        sz = 0
        while stack:
            cur = stack.pop()
            sz += 1
            for nxt in adj[cur]:
                if comp_id[nxt] == -1:
                    comp_id[nxt] = cid
                    stack.append(nxt)
        comp_sizes.append(sz)

    mol_to_comp = {int(oct4_mols[i]): comp_id[i] for i in range(n_oct)}
    return mol_to_comp, comp_sizes


def summarize_med1_oct4_contacts(
    med1_groups: list[list[int]],
    med1_to_oct4: dict[int, set[int]],
    oct4_comp: dict[int, int],
    comp_sizes: list[int],
) -> dict[str, float]:
    """Evaluate bridging metrics for a list of MED1 nodes (physical chains or parent-collapsed)."""
    n_nodes = len(med1_groups)
    k_oct_list = np.zeros(n_nodes, dtype=np.int32)
    m_all_list = np.zeros(n_nodes, dtype=np.int32)
    m_ge2_list = np.zeros(n_nodes, dtype=np.int32)
    k_ge2_list = np.zeros(n_nodes, dtype=np.int32)

    cross_oct_pairs_total = 0
    same_oct_pairs_total = 0
    unique_bridged_comp_pairs_all: set[tuple[int, int]] = set()
    unique_bridged_comp_pairs_ge2: set[tuple[int, int]] = set()
    sum_comp_pairs_all = 0
    sum_comp_pairs_ge2 = 0

    for i, members in enumerate(med1_groups):
        octs: set[int] = set()
        for m in members:
            octs.update(med1_to_oct4.get(m, ()))
        k = len(octs)
        k_oct_list[i] = k
        if k == 0:
            continue

        comp_counts: dict[int, int] = {}
        for o in octs:
            c = oct4_comp[o]
            comp_counts[c] = comp_counts.get(c, 0) + 1

        c_all = sorted(comp_counts.keys())
        c_ge2 = [c for c in c_all if comp_sizes[c] >= 2]
        m_all = len(c_all)
        m_ge2 = len(c_ge2)
        m_all_list[i] = m_all
        m_ge2_list[i] = m_ge2
        k_ge2_list[i] = sum(comp_counts[c] for c in c_ge2)

        # Pairwise OCT4 decomposition on this MED1 node
        tot_pairs = k * (k - 1) // 2
        same_pairs = sum(cnt * (cnt - 1) // 2 for cnt in comp_counts.values())
        cross_pairs = tot_pairs - same_pairs
        same_oct_pairs_total += same_pairs
        cross_oct_pairs_total += cross_pairs

        if m_all >= 2:
            sum_comp_pairs_all += m_all * (m_all - 1) // 2
            for a_i in range(m_all):
                for b_i in range(a_i + 1, m_all):
                    unique_bridged_comp_pairs_all.add((c_all[a_i], c_all[b_i]))
        if m_ge2 >= 2:
            sum_comp_pairs_ge2 += m_ge2 * (m_ge2 - 1) // 2
            for a_i in range(m_ge2):
                for b_i in range(a_i + 1, m_ge2):
                    unique_bridged_comp_pairs_ge2.add((c_ge2[a_i], c_ge2[b_i]))

    # Connected components of OCT4 clusters after adding MED1 bridges
    # (how many disconnected OCT4 components merge via MED1)
    n_comp_all_total = len(comp_sizes)
    n_comp_ge2_total = sum(1 for s in comp_sizes if s >= 2)

    contacting_all = m_all_list >= 1
    contacting_ge2 = m_ge2_list >= 1
    total_k = int(k_oct_list.sum())
    total_m = int(m_all_list.sum())
    total_intra_redundant = total_k - total_m
    total_pairs_all = cross_oct_pairs_total + same_oct_pairs_total

    # Histogram of m_all (0, 1, 2, 3, >=4)
    hist_m = {
        "frac_m_eq_0": float(np.mean(m_all_list == 0)),
        "frac_m_eq_1": float(np.mean(m_all_list == 1)),
        "frac_m_eq_2": float(np.mean(m_all_list == 2)),
        "frac_m_eq_3": float(np.mean(m_all_list == 3)),
        "frac_m_ge_4": float(np.mean(m_all_list >= 4)),
    }

    out = {
        "n_med1_nodes": float(n_nodes),
        "n_oct4_components_all": float(n_comp_all_total),
        "n_oct4_components_ge2": float(n_comp_ge2_total),
        "mean_oct4_partners_per_med1": float(k_oct_list.mean()),
        # All OCT4 components (size >= 1)
        "mean_distinct_oct4_comp_all_per_med1": float(m_all_list.mean()),
        "mean_distinct_oct4_comp_all_given_contact": (
            float(m_all_list[contacting_all].mean()) if np.any(contacting_all) else np.nan
        ),
        "frac_med1_bridging_ge2_comp_all": float(np.mean(m_all_list >= 2)),
        "frac_med1_bridging_ge3_comp_all": float(np.mean(m_all_list >= 3)),
        "mean_bridged_comp_pairs_all_per_med1": float(sum_comp_pairs_all / n_nodes),
        "system_unique_bridged_comp_pairs_all": float(len(unique_bridged_comp_pairs_all)),
        # Multi-chain OCT4 clusters only (size >= 2)
        "mean_distinct_oct4_comp_ge2_per_med1": float(m_ge2_list.mean()),
        "mean_distinct_oct4_comp_ge2_given_contact": (
            float(m_ge2_list[contacting_ge2].mean()) if np.any(contacting_ge2) else np.nan
        ),
        "frac_med1_bridging_ge2_comp_ge2": float(np.mean(m_ge2_list >= 2)),
        "mean_bridged_comp_pairs_ge2_per_med1": float(sum_comp_pairs_ge2 / n_nodes),
        "system_unique_bridged_comp_pairs_ge2": float(len(unique_bridged_comp_pairs_ge2)),
        # Inter-cluster vs intra-cluster decomposition
        "mean_intra_cluster_redundant_contacts_per_med1": float(total_intra_redundant / n_nodes),
        "frac_contacts_distinct_clusters": float(total_m / total_k) if total_k > 0 else np.nan,
        "frac_contacts_redundant_intra_cluster": (
            float(total_intra_redundant / total_k) if total_k > 0 else np.nan
        ),
        "cross_cluster_oct4_pairs_per_med1": float(cross_oct_pairs_total / n_nodes),
        "same_cluster_oct4_pairs_per_med1": float(same_oct_pairs_total / n_nodes),
        "system_cross_cluster_oct4_pairs": float(cross_oct_pairs_total),
        "system_same_cluster_oct4_pairs": float(same_oct_pairs_total),
        "frac_co_contacted_pairs_cross_cluster": (
            float(cross_oct_pairs_total / total_pairs_all) if total_pairs_all > 0 else np.nan
        ),
    }
    out.update(hist_m)
    return out


def analyze_task(task: TaskSpec) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    layout = load_molecule_layout(task.task_dir)
    med1_mols = layout.med1_mol_indices
    oct4_mols = layout.oct4_mol_indices
    med1_set = set(int(m) for m in med1_mols)
    oct4_set = set(int(m) for m in oct4_mols)

    physical_groups = [[int(m)] for m in med1_mols]
    parent_map: dict[int, list[int]] = {}
    for m in med1_mols:
        p = int(layout.parent_med1[m])
        parent_map.setdefault(p, []).append(int(m))
    parent_groups = [parent_map[p] for p in sorted(parent_map)]

    L = task.box_nm[0]
    box = task.box_nm
    u = mda.Universe(
        str(task.task_dir / "start.pdb"),
        str(task.task_dir / "output.dcd"),
    )
    assert len(u.trajectory) == 5000, f"{task.task_id}: expected 5000 frames, got {len(u.trajectory)}"

    modes = [("physical", physical_groups)]
    if task.med1_fragments > 1:
        modes.append(("parent_collapsed", parent_groups))

    accum: dict[str, list[dict[str, float]]] = {name: [] for name, _ in modes}

    for frame in SAMPLED_FRAMES:
        u.trajectory[frame - 1]
        raw_nm = u.atoms.positions.astype(np.float64) / 10.0
        assert np.all(np.isfinite(raw_nm)), f"Non-finite coordinates in {task.task_id} frame {frame}"
        pos_nm = np.mod(raw_nm, L)
        edges = build_contact_edges(pos_nm, box, layout.atom_mol, PRIMARY_CUTOFF_NM)
        oct4_comp, comp_sizes = oct4_only_components(oct4_mols, edges)

        med1_to_oct4: dict[int, set[int]] = {}
        for u_m, v_m in edges:
            ui, vi = int(u_m), int(v_m)
            if ui in med1_set and vi in oct4_set:
                med1_to_oct4.setdefault(ui, set()).add(vi)
            elif vi in med1_set and ui in oct4_set:
                med1_to_oct4.setdefault(vi, set()).add(ui)

        for mode_name, groups in modes:
            accum[mode_name].append(
                summarize_med1_oct4_contacts(groups, med1_to_oct4, oct4_comp, comp_sizes)
            )

    rows: list[dict[str, Any]] = []
    for mode_name, frame_dicts in accum.items():
        fdf = pd.DataFrame(frame_dicts)
        row: dict[str, Any] = {
            "system": task.system,
            "replicate": task.replicate,
            "mode": mode_name,
        }
        for col in fdf.columns:
            row[col] = float(fdf[col].mean(skipna=True))
        rows.append(row)

    print(
        f"[DONE] {task.task_id:24s} ({time.perf_counter()-t0:5.1f}s) | "
        f"m_all/MED1={rows[0]['mean_distinct_oct4_comp_all_per_med1']:.2f}, "
        f"bridge>=2={rows[0]['frac_med1_bridging_ge2_comp_all']:.3f}, "
        f"m_ge2/MED1={rows[0]['mean_distinct_oct4_comp_ge2_per_med1']:.2f}",
        flush=True,
    )
    return rows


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-c1171", action="store_true")
    parser.add_argument("--include-alt-cuts", action="store_true")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tasks = load_orig_tasks(TARGET_ORIG_SYSTEMS)
    if args.include_alt_cuts or args.include_c1171:
        extra = load_alt_cut_tasks(("M10O90D1-S2_c518", "M10O90D1-S2_c1171"))
        print(f"Found {len(extra)} completed alternate-cut trajectories (c518 + c1171).", flush=True)
        tasks.extend(extra)

    print(f"Starting R1.4 cross-cluster OCT4 bridging analysis: {len(tasks)} trajectories.", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(12, len(tasks))) as pool:
        nested = list(pool.map(analyze_task, tasks))
    print(f"Finished R1.4 in {time.perf_counter()-t0:.1f}s.", flush=True)

    rep_df = pd.DataFrame([r for sub in nested for r in sub])
    val_cols = [c for c in rep_df.columns if c not in ("system", "replicate", "mode")]
    grp_df = summarize_group(rep_df, ["system", "mode"], val_cols)

    # Matched Full vs Split-2 contrasts (physical and parent-collapsed) for +DNA (c518, c807, c1171) and -DNA
    contrast_rows: list[dict[str, Any]] = []
    for base_sys, split_sys in (
        ("M10O90D1", "M10O90D1-S2_c518"),
        ("M10O90D1", "M10O90D1-S2"),
        ("M10O90D1", "M10O90D1-S2_c1171"),
        ("M10O90", "M10O90-S2"),
    ):
        full_sub = rep_df[(rep_df["system"] == base_sys) & (rep_df["mode"] == "physical")]
        for mode in ("physical", "parent_collapsed"):
            sp_sub = rep_df[(rep_df["system"] == split_sys) & (rep_df["mode"] == mode)]
            if sp_sub.empty:
                continue
            merged = full_sub.merge(sp_sub, on="replicate", suffixes=("_Full", "_Split2"))
            crow: dict[str, Any] = {"pair": f"{split_sys}_vs_{base_sys}", "split_mode": mode}
            for col in val_cols:
                fvals = merged[f"{col}_Full"].to_numpy(dtype=np.float64)
                svals = merged[f"{col}_Split2"].to_numpy(dtype=np.float64)
                dvals = svals - fvals
                pvals = np.where(fvals != 0, 100.0 * dvals / fvals, np.nan)
                crow[f"{col}_Full_mean"] = float(np.nanmean(fvals))
                crow[f"{col}_Full_sd"] = float(np.nanstd(fvals, ddof=1))
                crow[f"{col}_Split2_mean"] = float(np.nanmean(svals))
                crow[f"{col}_Split2_sd"] = float(np.nanstd(svals, ddof=1))
                crow[f"{col}_delta_mean"] = float(np.nanmean(dvals))
                crow[f"{col}_delta_sd"] = float(np.nanstd(dvals, ddof=1))
                crow[f"{col}_pct_mean"] = float(np.nanmean(pvals))
                crow[f"{col}_pct_sd"] = float(np.nanstd(pvals, ddof=1))
            contrast_rows.append(crow)

    rep_df.to_csv(TABLES_DIR / "r1_4_bridging_by_replicate.csv", index=False)
    grp_df.to_csv(TABLES_DIR / "r1_4_bridging_group.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(TABLES_DIR / "r1_4_full_vs_split2_contrasts.csv", index=False)
    print(f"Saved R1.4 tables to {TABLES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

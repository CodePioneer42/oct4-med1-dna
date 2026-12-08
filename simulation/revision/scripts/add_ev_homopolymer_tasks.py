#!/usr/bin/env python3
"""Create and enqueue the 4-composition purely repulsive excluded-volume homopolymer controls (eps=0.0, R2.1/R2.2).

Parameter-free single-phase polymer null model:
  - Retains exact chain lengths (1,581 and 360 beads), exact 141.70 mM total residue concentration,
    exact MOFF harmonic backbone bonds (r0 = 0.38 nm, k = 1000 kJ/(mol*nm^2)), 1-2 exclusions,
    and MOFF sequence-averaged steric excluded volume (alpha_bar / r^12, shifted to 0 at rc = 2.0 nm).
  - Sets all attractive interactions to zero (eps = 0.0 kJ/mol), zero electrostatics, zero folded-domain
    restraints -> mathematically guaranteed single-phase (no droplet phase separation) at all chain lengths.
  - Verified on M0O100 calibration: LCC = 0.091 (MOFF: 0.089), deg_OCT4 = 0.86 (MOFF: 1.14).

Systems (1.5 us each at 10 fs timestep, 1.0 ns output stride):
  - work/M0O100_ev  (0 long 1581-mer + 100 short 360-mer, L = 75.000000 nm)
  - work/M10O90_ev  (10 long + 90 short, L = 82.668389 nm)
  - work/M25O75_ev  (25 long + 75 short, L = 92.035503 nm)
  - work/M50O50_ev  (50 long + 50 short, L = 104.381999 nm)
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ORIG_ROOT = Path("/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731")

EV_SPECS: tuple[tuple[str, str, int, int, float, int], ...] = (
    ("M0O100_ev", "M0O100", 0, 100, 75.000000, 2),
    ("M10O90_ev", "M10O90", 10, 90, 82.668389, 2),
    ("M25O75_ev", "M25O75", 25, 75, 92.035503, 3),
    ("M50O50_ev", "M50O50", 50, 50, 104.381999, 4),
)

TOTAL_STEPS = 150_000_000   # 1.5 us at 10 fs timestep (equilibrates < 0.1 us)
OUTPUT_INTERVAL = 100_000   # 1.0 ns per frame (1,500 frames)
MED1_LENGTH = 1581
OCT4_LENGTH = 360


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_orig_manifest() -> dict[str, dict[str, str]]:
    with (ORIG_ROOT / "task_manifest.tsv").open(newline="", encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f, delimiter="\t")}


def write_molecule_map(task_dir: Path, n_med1: int, n_oct4: int) -> None:
    rows: list[dict[str, Any]] = []
    offset = 0
    for idx in range(1, n_med1 + 1):
        rows.append({
            "molecule_id": f"MED1_{idx:03d}_F1",
            "molecule_type": "MED1",
            "parent_med1": idx,
            "fragment": 1,
            "particle_start": offset,
            "particle_stop_exclusive": offset + MED1_LENGTH,
            "residue_start": 1,
            "residue_stop_inclusive": MED1_LENGTH,
        })
        offset += MED1_LENGTH
    for idx in range(1, n_oct4 + 1):
        rows.append({
            "molecule_id": f"OCT4_{idx:03d}",
            "molecule_type": "OCT4",
            "parent_med1": "",
            "fragment": "",
            "particle_start": offset,
            "particle_stop_exclusive": offset + OCT4_LENGTH,
            "residue_start": 1,
            "residue_stop_inclusive": OCT4_LENGTH,
        })
        offset += OCT4_LENGTH
    fields = (
        "molecule_id",
        "molecule_type",
        "parent_med1",
        "fragment",
        "particle_start",
        "particle_stop_exclusive",
        "residue_start",
        "residue_stop_inclusive",
    )
    out = task_dir / "molecule_map.tsv"
    tmp = out.with_suffix(".tsv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


def setup_tasks() -> list[str]:
    orig_manifest = load_orig_manifest()
    manifest_path = ROOT / "task_manifest.tsv"
    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    existing_ids = {r["task_id"] for r in existing_rows}
    next_pri = max(int(r["priority"]) for r in existing_rows) + 1
    created_tids: list[str] = []

    for sys_name, orig_sys, n_med1, n_oct4, box_nm, est_h in EV_SPECS:
        tid = f"work/{sys_name}"
        orig_tid = f"work/{orig_sys}"
        orig_row = orig_manifest[orig_tid]
        src_pdb = ORIG_ROOT / "tasks" / orig_tid / "start.pdb"
        assert src_pdb.is_file(), f"Missing original start.pdb: {src_pdb}"

        tdir = ROOT / "tasks" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        dst_pdb = tdir / "start.pdb"
        if not dst_pdb.exists():
            shutil.copyfile(src_pdb, dst_pdb)
            print(f"Copied {tid}/start.pdb <- {orig_tid}/start.pdb")
        else:
            assert sha256(dst_pdb) == sha256(src_pdb), f"SHA256 mismatch on {dst_pdb}"
            print(f"Verified existing {tid}/start.pdb")

        wrapper = tdir / "run.sh"
        shutil.copyfile(ROOT / "common" / "task_run.sh", wrapper)
        wrapper.chmod(0o755)
        write_molecule_map(tdir, n_med1, n_oct4)

        if tid not in existing_ids:
            existing_rows.append({
                "priority": str(next_pri),
                "task_id": tid,
                "system": sys_name,
                "replicate": "work",
                "tier": "P0",
                "series_tags": "homopolymer,eps=0.0,r2_null",
                "n_med1": str(n_med1),
                "n_oct4": str(n_oct4),
                "n_dna": "0",
                "med1_fragments": "1",
                "med1_cut_residues": "",
                "salt_mM": "0.0",
                "box_a_nm": f"{box_nm:.6f}",
                "box_b_nm": f"{box_nm:.6f}",
                "box_c_nm": f"{box_nm:.6f}",
                "coord_seed": orig_row["coord_seed"],
                "seed": orig_row["seed"],
                "total_steps": str(TOTAL_STEPS),
                "output_interval": str(OUTPUT_INTERVAL),
                "est_hours_4090": str(est_h),
                "parent_task": f"orig:{orig_tid}",
                "coordinate_source": f"exact_copy_of_orig:{orig_tid}",
            })
            next_pri += 1
        created_tids.append(tid)

    tmp_m = manifest_path.with_suffix(".tsv.tmp")
    with tmp_m.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(existing_rows)
    os.replace(tmp_m, manifest_path)
    print(f"Updated {manifest_path} ({len(existing_rows)} total tasks).")

    dm_path = ROOT / "design_matrix.tsv"
    with dm_path.open(newline="", encoding="utf-8") as f:
        dm_reader = csv.DictReader(f, delimiter="\t")
        dm_fields = list(dm_reader.fieldnames or [])
        dm_rows = list(dm_reader)
    dm_systems = {r["system"] for r in dm_rows}
    for sys_name, orig_sys, *_ in EV_SPECS:
        if sys_name not in dm_systems:
            dm_rows.append({
                "series": "homopolymer_ev_null",
                "comparison": "excluded_volume_homopolymer_eps0",
                "condition": orig_sys,
                "system": sys_name,
                "tier": "P0",
                "addresses": "R2.1,R2.2",
            })
    tmp_dm = dm_path.with_suffix(".tsv.tmp")
    with tmp_dm.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=dm_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(dm_rows)
    os.replace(tmp_dm, dm_path)
    return created_tids


def enqueue_tasks(tids: list[str]) -> None:
    """Insert the 4 fast EV homopolymer tasks right before work-1/M50O0_142mM under flock."""
    queue_path = ROOT / "priority_queue.txt"
    lock_path = ROOT / "logs" / "queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            lines = queue_path.read_text(encoding="utf-8").splitlines()
            existing_q = {l.split("#", 1)[0].strip() for l in lines if l.split("#", 1)[0].strip()}
            to_add = [t for t in tids if t not in existing_q]
            if not to_add:
                print("All EV homopolymer tasks are already in priority_queue.txt.")
                return

            insert_idx = len(lines)
            for i, line in enumerate(lines):
                if line.split("#", 1)[0].strip() == "work-1/M50O0_142mM":
                    insert_idx = i
                    break

            new_lines = lines[:insert_idx] + to_add + lines[insert_idx:]
            tmp_q = queue_path.with_suffix(".txt.tmp")
            tmp_q.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            os.replace(tmp_q, queue_path)
            print(f"Enqueued {len(to_add)} EV homopolymer tasks at line {insert_idx + 1} of priority_queue.txt:")
            for t in to_add:
                print(f"  + {t}")
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enqueue", action="store_true", help="Insert tasks into priority_queue.txt under lock")
    args = parser.parse_args()
    tids = setup_tasks()
    if args.enqueue:
        enqueue_tasks(tids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

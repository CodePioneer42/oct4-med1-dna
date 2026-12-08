#!/usr/bin/env python3
"""Create and enqueue the structured-domain vs. C-IDR Split-2 control (M10O90D1-S2_c518, n=3).

Cuts each MED1 chain after 1-based residue 518 (exact C-terminal boundary of restrained
structured region M4: residues 361-518):
  - Fragment 1 (residues 1-518,   518 aa, net charge +8.25e): complete N-terminal structured
    domain (M1-M4: 77-232, 252-274, 287-349, 361-518) + N-tail (1-76).
  - Fragment 2 (residues 519-1581, 1,063 aa, net charge +22.75e): complete unrestrained C-IDR.

Topology & matching guarantees:
  - Removes exactly 1 backbone bond (518-519) and 1 nonbonded exclusion (3,651 -> 3,650),
    with 0 angles, 0 dihedrals, and 0 native pairs removed.
  - Byte-for-byte identical start.pdb, box (82.668389 nm), salt (82.0 mM), and dynamics seed
    matched to orig:{rep}/M10O90D1 across all 3 replicates (work, work-1, work-2; 5 us each).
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

SYSTEM_NAME = "M10O90D1-S2_c518"
ORIG_SYSTEM = "M10O90D1"
REPLICATES = ("work", "work-1", "work-2")
CUT_RESIDUE = 518
MED1_LENGTH = 1581
OCT4_LENGTH = 360
DNA_LENGTH = 400
N_MED1 = 10
N_OCT4 = 90
N_DNA = 1
SALT_MM = 82.0
BOX_NM = 75.0 * ((N_MED1 * MED1_LENGTH + N_OCT4 * OCT4_LENGTH) / (100 * OCT4_LENGTH)) ** (1.0 / 3.0)
TOTAL_STEPS = 500_000_000   # 5 us at 10 fs
OUTPUT_INTERVAL = 100_000   # 1 ns per frame
EST_HOURS_4090 = 17


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_orig_manifest() -> dict[str, dict[str, str]]:
    with (ORIG_ROOT / "task_manifest.tsv").open(newline="", encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f, delimiter="\t")}


def write_molecule_map(task_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    offset = 0
    boundaries = (0, CUT_RESIDUE, MED1_LENGTH)
    for parent_idx in range(1, N_MED1 + 1):
        for frag_idx, (local_s, local_e) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
            rows.append({
                "molecule_id": f"MED1_{parent_idx:03d}_F{frag_idx}",
                "molecule_type": "MED1",
                "parent_med1": parent_idx,
                "fragment": frag_idx,
                "particle_start": offset + local_s,
                "particle_stop_exclusive": offset + local_e,
                "residue_start": local_s + 1,
                "residue_stop_inclusive": local_e,
            })
        offset += MED1_LENGTH
    for idx in range(1, N_OCT4 + 1):
        rows.append({
            "molecule_id": f"OCT4_{idx:03d}",
            "molecule_type": "OCT4",
            "parent_med1": "",
            "fragment": 1,
            "particle_start": offset,
            "particle_stop_exclusive": offset + OCT4_LENGTH,
            "residue_start": 1,
            "residue_stop_inclusive": OCT4_LENGTH,
        })
        offset += OCT4_LENGTH
    for idx in range(1, N_DNA + 1):
        rows.append({
            "molecule_id": f"DNA_{idx:03d}",
            "molecule_type": "DNA",
            "parent_med1": "",
            "fragment": 1,
            "particle_start": offset,
            "particle_stop_exclusive": offset + DNA_LENGTH,
            "residue_start": 1,
            "residue_stop_inclusive": DNA_LENGTH,
        })
        offset += DNA_LENGTH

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

    for rep in REPLICATES:
        tid = f"{rep}/{SYSTEM_NAME}"
        orig_tid = f"{rep}/{ORIG_SYSTEM}"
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
        write_molecule_map(tdir)

        if tid not in existing_ids:
            existing_rows.append({
                "priority": str(next_pri),
                "task_id": tid,
                "system": SYSTEM_NAME,
                "replicate": rep,
                "tier": "P1",
                "series_tags": "chain_length_alt_cut,structured_idr_boundary",
                "n_med1": str(N_MED1),
                "n_oct4": str(N_OCT4),
                "n_dna": str(N_DNA),
                "med1_fragments": "2",
                "med1_cut_residues": str(CUT_RESIDUE),
                "salt_mM": f"{SALT_MM:.1f}",
                "box_a_nm": f"{BOX_NM:.6f}",
                "box_b_nm": f"{BOX_NM:.6f}",
                "box_c_nm": f"{BOX_NM:.6f}",
                "coord_seed": orig_row["coord_seed"],
                "seed": orig_row["seed"],
                "total_steps": str(TOTAL_STEPS),
                "output_interval": str(OUTPUT_INTERVAL),
                "est_hours_4090": str(EST_HOURS_4090),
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
    if SYSTEM_NAME not in dm_systems:
        dm_rows.append({
            "series": "cleavage_position",
            "comparison": "10pct_D1_alt_cut",
            "condition": "Split2_c518_structured_vs_IDR",
            "system": SYSTEM_NAME,
            "tier": "P1",
            "addresses": "R1.4",
        })
    tmp_dm = dm_path.with_suffix(".tsv.tmp")
    with tmp_dm.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=dm_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(dm_rows)
    os.replace(tmp_dm, dm_path)
    return created_tids


def enqueue_tasks(tids: list[str]) -> None:
    """Insert the 3 c518 Split-2 tasks right before work-1/2x_M10O90D1 under flock."""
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
                print("All c518 Split-2 tasks are already in priority_queue.txt.")
                return

            insert_idx = len(lines)
            for i, line in enumerate(lines):
                if line.split("#", 1)[0].strip() == "work-1/2x_M10O90D1":
                    insert_idx = i
                    break

            new_lines = lines[:insert_idx] + to_add + lines[insert_idx:]
            tmp_q = queue_path.with_suffix(".txt.tmp")
            tmp_q.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            os.replace(tmp_q, queue_path)
            print(f"Enqueued {len(to_add)} c518 Split-2 tasks at line {insert_idx + 1} of priority_queue.txt:")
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

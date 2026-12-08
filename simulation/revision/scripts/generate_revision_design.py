#!/usr/bin/env python3
"""Generate the JCIM revision simulation task matrix, start structures, and priority queue.

Guarantees exact consistency with
/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731:
  - Uses the identical OpenABC 1.0.7 copy and identical atomistic PDB templates.
  - Uses the identical residue-concentration formula (141.6993337 mM).
  - Byte-for-byte copies matched start.pdb coordinates and dynamics seeds for
    all perturbation tasks (150 mM salt controls and c1171 cleavage control).
  - Uses identical matched DNA-addition insertion for M50O0_142mM -> M50O0D1_142mM.
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ORIG_ROOT = Path("/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731")
sys.path.insert(0, str(ROOT / "OpenABC"))

import numpy as np
import pandas as pd
from openabc.utils import (
    atomistic_pdb_to_ca_pdb,
    atomistic_pdb_to_nucleotide_pdb,
    parse_pdb,
    write_pdb,
)
from openabc.utils.insert import insert_molecules_dataframe


MED1_LENGTH = 1581
OCT4_LENGTH = 360
DNA_LENGTH = 400
BASE_BOX_NM = 75.0
BASE_RESIDUES = 100 * OCT4_LENGTH  # 36,000 residues in 75^3 nm^3 = 141.6993337 mM
REPLICATES = ("work", "work-1", "work-2")
TOTAL_STEPS = 500_000_000
OUTPUT_INTERVAL = 100_000
MAX_INSERTION_ATTEMPTS = 250_000


def matched_residue_box_nm(n_med1: int, n_oct4: int) -> float:
    residues = n_med1 * MED1_LENGTH + n_oct4 * OCT4_LENGTH
    return BASE_BOX_NM * (residues / BASE_RESIDUES) ** (1.0 / 3.0)


BOX_M50O0_142MM = matched_residue_box_nm(50, 0)      # 97.482927 nm
BOX_2X_M10O90D1 = matched_residue_box_nm(20, 180)    # 104.155644 nm
BOX_M10O90 = matched_residue_box_nm(10, 90)          # 82.668389 nm
BOX_M0O100 = BASE_BOX_NM                             # 75.000000 nm

# Explicit priority order: urgent/decision-gating & short jobs first, longest jobs last.
PRIORITY_QUEUE: tuple[str, ...] = (
    # Wave 1: 4 decision-gating / urgent first replicates (immediate 4-GPU launch)
    "work/M10O90D1_150mM",
    "work/M10O90D1-S2_150mM",
    "work/M50O0_142mM",
    "work/M50O0_slab",
    # Wave 2: Fast completion of 1-rep across all remaining systems + all short 13-17 h jobs
    "work/M0O100D1_150mM",
    "work/M10O90D1-S2_c1171",
    "work/M50O0D1_142mM",
    "work-1/M0O100D1_150mM",
    "work-2/M0O100D1_150mM",
    "work-1/M10O90D1_150mM",
    "work-2/M10O90D1_150mM",
    "work-1/M10O90D1-S2_150mM",
    "work-2/M10O90D1-S2_150mM",
    "work-1/M10O90D1-S2_c1171",
    "work-2/M10O90D1-S2_c1171",
    # Wave 3: Remaining medium-length P0 replicates (~26 h each)
    "work-1/M50O0_142mM",
    "work-1/M50O0D1_142mM",
    "work-2/M50O0_142mM",
    "work-2/M50O0D1_142mM",
    "work-1/M50O0_slab",
    "work-2/M50O0_slab",
    # Wave 4: Longest tasks (~32 h each, 2x system-size check)
    "work/2x_M10O90D1",
    "work-1/2x_M10O90D1",
    "work-2/2x_M10O90D1",
)
PRIORITY_BY_TASK = {tid: idx for idx, tid in enumerate(PRIORITY_QUEUE, start=1)}

MANIFEST_FIELDS = (
    "priority",
    "task_id",
    "system",
    "replicate",
    "tier",
    "series_tags",
    "n_med1",
    "n_oct4",
    "n_dna",
    "med1_fragments",
    "med1_cut_residues",
    "salt_mM",
    "box_a_nm",
    "box_b_nm",
    "box_c_nm",
    "coord_seed",
    "seed",
    "total_steps",
    "output_interval",
    "est_hours_4090",
    "parent_task",
    "coordinate_source",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_pdb_atoms(path: Path) -> int:
    with path.open(encoding="utf-8", errors="replace") as handle:
        return sum(line.startswith(("ATOM  ", "HETATM")) for line in handle)


def atomic_write_pdb(atoms: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    write_pdb(atoms, str(temporary))
    os.replace(temporary, destination)


def write_tsv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_orig_manifest() -> dict[str, dict[str, str]]:
    manifest = ORIG_ROOT / "task_manifest.tsv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        return {row["task_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


def insert_species(
    template: pd.DataFrame,
    n_molecules: int,
    box_nm: float,
    existing: pd.DataFrame | None,
) -> pd.DataFrame | None:
    if n_molecules == 0:
        return existing
    before = 0 if existing is None else len(existing.index)
    atoms = insert_molecules_dataframe(
        template,
        n_mol=n_molecules,
        radius=0.5,
        existing_atoms=existing,
        max_n_attempts=MAX_INSERTION_ATTEMPTS,
        box=[box_nm, box_nm, box_nm],
        reset_serial=True,
    )
    expected = before + n_molecules * len(template.index)
    if len(atoms.index) != expected:
        raise RuntimeError(
            f"Insertion produced {len(atoms.index)} particles; expected {expected}"
        )
    return atoms


def install_wrapper(task_dir: Path) -> None:
    wrapper = task_dir / "run.sh"
    shutil.copyfile(ROOT / "common" / "task_run.sh", wrapper)
    wrapper.chmod(0o755)


def ensure_generated_start(task_id: str, expected_atoms: int, producer: Any) -> Path:
    task_dir = ROOT / "tasks" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    start = task_dir / "start.pdb"
    if start.exists():
        actual = count_pdb_atoms(start)
        if actual != expected_atoms:
            raise RuntimeError(
                f"Existing {start} has {actual} particles; expected {expected_atoms}"
            )
        print(f"Reuse existing {task_id}/start.pdb", flush=True)
    else:
        atoms = producer()
        if len(atoms.index) != expected_atoms:
            raise RuntimeError(
                f"{task_id}: producer returned {len(atoms.index)} particles; "
                f"expected {expected_atoms}"
            )
        atomic_write_pdb(atoms, start)
        print(f"Generated {task_id}/start.pdb ({expected_atoms} atoms)", flush=True)
    install_wrapper(task_dir)
    return start


def copy_matched_start(task_id: str, source: Path, expected_atoms: int) -> Path:
    if not source.is_file():
        raise FileNotFoundError(source)
    task_dir = ROOT / "tasks" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    start = task_dir / "start.pdb"
    if start.exists():
        if count_pdb_atoms(start) != expected_atoms or sha256(start) != sha256(source):
            raise RuntimeError(f"Existing {start} differs from {source}")
        print(f"Verified matched {task_id}/start.pdb", flush=True)
    else:
        shutil.copyfile(source, start)
        print(f"Copied matched {task_id}/start.pdb <- {source.name}", flush=True)
    install_wrapper(task_dir)
    return start


def write_molecule_map(row: dict[str, Any]) -> None:
    mapping: list[dict[str, Any]] = []
    particle_offset = 0
    raw_cuts = str(row["med1_cut_residues"]).strip()
    cuts = tuple(int(c) for c in raw_cuts.split(",") if c.strip()) if raw_cuts else ()
    boundaries = (0,) + cuts + (MED1_LENGTH,)
    for parent_index in range(1, int(row["n_med1"]) + 1):
        for fragment_index, (local_start, local_stop) in enumerate(
            zip(boundaries[:-1], boundaries[1:]), start=1
        ):
            mapping.append(
                {
                    "molecule_id": f"MED1_{parent_index:03d}_F{fragment_index}",
                    "molecule_type": "MED1",
                    "parent_med1": parent_index,
                    "fragment": fragment_index,
                    "particle_start": particle_offset + local_start,
                    "particle_stop_exclusive": particle_offset + local_stop,
                    "residue_start": local_start + 1,
                    "residue_stop_inclusive": local_stop,
                }
            )
        particle_offset += MED1_LENGTH
    for molecule_index in range(1, int(row["n_oct4"]) + 1):
        mapping.append(
            {
                "molecule_id": f"OCT4_{molecule_index:03d}",
                "molecule_type": "OCT4",
                "parent_med1": "",
                "fragment": 1,
                "particle_start": particle_offset,
                "particle_stop_exclusive": particle_offset + OCT4_LENGTH,
                "residue_start": 1,
                "residue_stop_inclusive": OCT4_LENGTH,
            }
        )
        particle_offset += OCT4_LENGTH
    for molecule_index in range(1, int(row["n_dna"]) + 1):
        mapping.append(
            {
                "molecule_id": f"DNA_{molecule_index:03d}",
                "molecule_type": "DNA",
                "parent_med1": "",
                "fragment": 1,
                "particle_start": particle_offset,
                "particle_stop_exclusive": particle_offset + DNA_LENGTH,
                "residue_start": 1,
                "residue_stop_inclusive": DNA_LENGTH,
            }
        )
        particle_offset += DNA_LENGTH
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
    task_dir = ROOT / "tasks" / row["task_id"]
    task_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(task_dir / "molecule_map.tsv", mapping, fields)


def make_row(
    replicate: str,
    system: str,
    tier: str,
    tags: str,
    n_med1: int,
    n_oct4: int,
    n_dna: int,
    med1_cuts: tuple[int, ...],
    salt_mM: float,
    box_nm: tuple[float, float, float],
    coord_seed: int,
    seed: int,
    est_hours_4090: int,
    parent_task: str,
    coordinate_source: str,
) -> dict[str, Any]:
    task_id = f"{replicate}/{system}"
    return {
        "priority": PRIORITY_BY_TASK[task_id],
        "task_id": task_id,
        "system": system,
        "replicate": replicate,
        "tier": tier,
        "series_tags": tags,
        "n_med1": n_med1,
        "n_oct4": n_oct4,
        "n_dna": n_dna,
        "med1_fragments": len(med1_cuts) + 1,
        "med1_cut_residues": ",".join(str(c) for c in med1_cuts),
        "salt_mM": f"{salt_mM:.1f}",
        "box_a_nm": f"{box_nm[0]:.6f}",
        "box_b_nm": f"{box_nm[1]:.6f}",
        "box_c_nm": f"{box_nm[2]:.6f}",
        "coord_seed": coord_seed,
        "seed": seed,
        "total_steps": TOTAL_STEPS,
        "output_interval": OUTPUT_INTERVAL,
        "est_hours_4090": est_hours_4090,
        "parent_task": parent_task,
        "coordinate_source": coordinate_source,
    }


def main() -> int:
    orig_manifest = load_orig_manifest()

    with tempfile.TemporaryDirectory(prefix="revision_design_") as scratch_name:
        scratch = Path(scratch_name)
        med1_cg = scratch / "MED1_CA.pdb"
        oct4_cg = scratch / "OCT4_CA.pdb"
        dna_cg = scratch / "DNA_CG.pdb"
        atomistic_pdb_to_ca_pdb(str(ROOT / "inputs" / "MED1-alphafold.pdb"), str(med1_cg))
        atomistic_pdb_to_ca_pdb(str(ROOT / "inputs" / "OCT4.pdb"), str(oct4_cg))
        atomistic_pdb_to_nucleotide_pdb(str(ROOT / "inputs" / "all_atom_200bpDNA.pdb"), str(dna_cg))
        med1_atoms = parse_pdb(str(med1_cg))
        oct4_atoms = parse_pdb(str(oct4_cg))
        dna_atoms = parse_pdb(str(dna_cg))
        assert len(med1_atoms.index) == MED1_LENGTH
        assert len(oct4_atoms.index) == OCT4_LENGTH
        assert len(dna_atoms.index) == DNA_LENGTH

        rows_by_task: dict[str, dict[str, Any]] = {}

        for rep_idx, rep in enumerate(REPLICATES, start=1):
            # --- S1: M50O0_142mM (P0; R1.2, R2.1, R2.3) ---
            s1_coord_seed = 2_026_120_100 + rep_idx * 100 + 1
            s1_dyn_seed = 2_026_121_000 + rep_idx * 100 + 1
            s1_id = f"{rep}/M50O0_142mM"
            s1_expected = 50 * MED1_LENGTH

            def build_s1(seed=s1_coord_seed) -> pd.DataFrame:
                np.random.seed(seed)
                atoms = insert_species(med1_atoms, 50, BOX_M50O0_142MM, None)
                assert atoms is not None
                return atoms

            s1_start = ensure_generated_start(s1_id, s1_expected, build_s1)
            rows_by_task[s1_id] = make_row(
                rep, "M50O0_142mM", "P0", "pure_med1_matched,dna_addition",
                50, 0, 0, (), 82.0, (BOX_M50O0_142MM,) * 3,
                s1_coord_seed, s1_dyn_seed, 26, "", "random_insertion",
            )

            # --- S2: M50O0D1_142mM (P0; R1.2, R2.1, R2.3) ---
            s2_coord_seed = s1_coord_seed + 50_000
            s2_id = f"{rep}/M50O0D1_142mM"
            s2_expected = 50 * MED1_LENGTH + DNA_LENGTH

            def build_s2(parent=s1_start, seed=s2_coord_seed) -> pd.DataFrame:
                np.random.seed(seed)
                proteins = parse_pdb(str(parent))
                atoms = insert_species(dna_atoms, 1, BOX_M50O0_142MM, proteins)
                assert atoms is not None
                return atoms

            ensure_generated_start(s2_id, s2_expected, build_s2)
            rows_by_task[s2_id] = make_row(
                rep, "M50O0D1_142mM", "P0", "pure_med1_matched,dna_addition",
                50, 0, 1, (), 82.0, (BOX_M50O0_142MM,) * 3,
                s2_coord_seed, s1_dyn_seed, 26, s1_id, f"added_DNA_to:{s1_id}",
            )

            # --- S3: M50O0_slab (P0; R2.3, R2.4) ---
            # Start structure created by scripts/prepare_slab_starts.py via corrected-FF NPT collapse
            s3_id = f"{rep}/M50O0_slab"
            s3_dir = ROOT / "tasks" / s3_id
            s3_dir.mkdir(parents=True, exist_ok=True)
            install_wrapper(s3_dir)
            s3_dyn_seed = 2_026_121_000 + rep_idx * 100 + 3
            rows_by_task[s3_id] = make_row(
                rep, "M50O0_slab", "P0", "pure_med1_slab,phase_separation",
                50, 0, 0, (), 82.0, (60.0, 60.0, 300.0),
                0, s3_dyn_seed, 26, f"orig:{rep}/M50O0",
                f"npt_collapse_from_orig:{rep}/M50O0/final.pdb",
            )

            # --- S4 & S5: M10O90D1_150mM & M10O90D1-S2_150mM (P0; R1.5) ---
            orig_m10d1 = orig_manifest[f"{rep}/M10O90D1"]
            orig_m10d1_pdb = ORIG_ROOT / "tasks" / rep / "M10O90D1" / "start.pdb"
            m10d1_expected = 10 * MED1_LENGTH + 90 * OCT4_LENGTH + DNA_LENGTH

            s4_id = f"{rep}/M10O90D1_150mM"
            copy_matched_start(s4_id, orig_m10d1_pdb, m10d1_expected)
            rows_by_task[s4_id] = make_row(
                rep, "M10O90D1_150mM", "P0", "salt_150mM,chain_length",
                10, 90, 1, (), 150.0, (BOX_M10O90,) * 3,
                int(orig_m10d1["coord_seed"]), int(orig_m10d1["seed"]), 17,
                f"orig:{rep}/M10O90D1", f"exact_copy_of_orig:{rep}/M10O90D1",
            )

            s5_id = f"{rep}/M10O90D1-S2_150mM"
            copy_matched_start(s5_id, orig_m10d1_pdb, m10d1_expected)
            rows_by_task[s5_id] = make_row(
                rep, "M10O90D1-S2_150mM", "P0", "salt_150mM,chain_length",
                10, 90, 1, (807,), 150.0, (BOX_M10O90,) * 3,
                int(orig_m10d1["coord_seed"]), int(orig_m10d1["seed"]), 17,
                s4_id, f"exact_copy_of_orig:{rep}/M10O90D1",
            )

            # --- S6: M0O100D1_150mM (P1; R1.5) ---
            orig_m0d1 = orig_manifest[f"{rep}/M0O100D1"]
            orig_m0d1_pdb = ORIG_ROOT / "tasks" / rep / "M0O100D1" / "start.pdb"
            m0d1_expected = 100 * OCT4_LENGTH + DNA_LENGTH

            s6_id = f"{rep}/M0O100D1_150mM"
            copy_matched_start(s6_id, orig_m0d1_pdb, m0d1_expected)
            rows_by_task[s6_id] = make_row(
                rep, "M0O100D1_150mM", "P1", "salt_150mM",
                0, 100, 1, (), 150.0, (BOX_M0O100,) * 3,
                int(orig_m0d1["coord_seed"]), int(orig_m0d1["seed"]), 13,
                f"orig:{rep}/M0O100D1", f"exact_copy_of_orig:{rep}/M0O100D1",
            )

            # --- S7: 2x_M10O90D1 (P1; R1.2 system-size check) ---
            s7_coord_seed = 2_026_120_100 + rep_idx * 100 + 7
            s7_dyn_seed = 2_026_121_000 + rep_idx * 100 + 7
            s7_id = f"{rep}/2x_M10O90D1"
            s7_expected = 20 * MED1_LENGTH + 180 * OCT4_LENGTH + DNA_LENGTH

            def build_s7(seed=s7_coord_seed) -> pd.DataFrame:
                np.random.seed(seed)
                atoms = insert_species(med1_atoms, 20, BOX_2X_M10O90D1, None)
                atoms = insert_species(oct4_atoms, 180, BOX_2X_M10O90D1, atoms)
                atoms = insert_species(dna_atoms, 1, BOX_2X_M10O90D1, atoms)
                assert atoms is not None
                return atoms

            ensure_generated_start(s7_id, s7_expected, build_s7)
            rows_by_task[s7_id] = make_row(
                rep, "2x_M10O90D1", "P1", "system_size_2x",
                20, 180, 1, (), 82.0, (BOX_2X_M10O90D1,) * 3,
                s7_coord_seed, s7_dyn_seed, 32, "", "random_insertion",
            )

            # --- S8: M10O90D1-S2_c1171 (P1; R1.4 alternative cleavage site) ---
            s8_id = f"{rep}/M10O90D1-S2_c1171"
            copy_matched_start(s8_id, orig_m10d1_pdb, m10d1_expected)
            rows_by_task[s8_id] = make_row(
                rep, "M10O90D1-S2_c1171", "P1", "chain_length_alt_cut",
                10, 90, 1, (1171,), 82.0, (BOX_M10O90,) * 3,
                int(orig_m10d1["coord_seed"]), int(orig_m10d1["seed"]), 17,
                f"orig:{rep}/M10O90D1", f"exact_copy_of_orig:{rep}/M10O90D1",
            )

    ordered = [rows_by_task[tid] for tid in PRIORITY_QUEUE]
    for row in ordered:
        write_molecule_map(row)

    write_tsv(ROOT / "task_manifest.tsv", ordered, MANIFEST_FIELDS)
    (ROOT / "priority_queue.txt").write_text(
        "\n".join(PRIORITY_QUEUE) + "\n", encoding="utf-8"
    )

    matrix_rows = [
        {"series": "pure_med1_matched_conc", "comparison": "141.70mM_pure_MED1_DNA", "condition": "D0", "system": "M50O0_142mM", "tier": "P0", "addresses": "R1.2,R2.1,R2.3"},
        {"series": "pure_med1_matched_conc", "comparison": "141.70mM_pure_MED1_DNA", "condition": "+D1", "system": "M50O0D1_142mM", "tier": "P0", "addresses": "R1.2,R2.1,R2.3"},
        {"series": "phase_separation", "comparison": "pure_MED1_slab", "condition": "slab_60x60x300", "system": "M50O0_slab", "tier": "P0", "addresses": "R2.3,R2.4"},
        {"series": "salt_sensitivity", "comparison": "150mM_triad", "condition": "OCT4_only_D1", "system": "M0O100D1_150mM", "tier": "P1", "addresses": "R1.5"},
        {"series": "salt_sensitivity", "comparison": "150mM_triad", "condition": "10pct_Full_D1", "system": "M10O90D1_150mM", "tier": "P0", "addresses": "R1.5"},
        {"series": "salt_sensitivity", "comparison": "150mM_triad", "condition": "10pct_Split2_D1", "system": "M10O90D1-S2_150mM", "tier": "P0", "addresses": "R1.5"},
        {"series": "system_size", "comparison": "2x_volume_10pct_D1", "condition": "2x_Full_D1", "system": "2x_M10O90D1", "tier": "P1", "addresses": "R1.2"},
        {"series": "cleavage_position", "comparison": "10pct_D1_alt_cut", "condition": "Split2_c1171", "system": "M10O90D1-S2_c1171", "tier": "P1", "addresses": "R1.4"},
    ]
    write_tsv(
        ROOT / "design_matrix.tsv",
        matrix_rows,
        ("series", "comparison", "condition", "system", "tier", "addresses"),
    )
    print(f"Generated {len(ordered)} revision tasks (15 P0 + 9 P1).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

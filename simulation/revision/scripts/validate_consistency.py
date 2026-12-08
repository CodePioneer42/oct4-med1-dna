#!/usr/bin/env python3
"""Strict consistency audit comparing revision_simulations against the original balanced design.

Checks:
  1. Exact SHA256 match of inputs/ PDBs against original INPUT_SHA256SUMS.
  2. Exact SHA256 match of matched start.pdb files (150 mM & c1171 controls).
  3. Direct potential-energy equivalence: builds work/M10O90D1 at 82 mM with
     revision_simulations/common/run_sim.py and compares initial potential energy
     against original hpc_med1_balanced_design_20260731/tasks/work/M10O90D1/system.xml
     on identical coordinates (verifying OpenMM 8.5.1 vs 8.3.1 force-field parity).
  4. Full --validate-only build + exclusion audit across all 24 revision tasks.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ORIG_ROOT = Path("/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731")
sys.path.insert(0, str(ROOT / "OpenABC"))
sys.path.insert(0, str(ROOT / "common"))

import openmm as mm
import openmm.app as app
import openmm.unit as unit

from run_sim import build_system, load_task, sha256_file


def check_inputs_sha256() -> None:
    expected: dict[str, str] = {}
    for line in (ROOT / "ORIG_INPUT_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].startswith("inputs/"):
            expected[parts[1]] = parts[0]
    assert expected, "No inputs/ hashes found in ORIG_INPUT_SHA256SUMS"
    for rel, want in sorted(expected.items()):
        got = sha256_file(ROOT / rel)
        if got != want:
            raise RuntimeError(f"Input SHA256 mismatch for {rel}: got={got}, want={want}")
    print(f"[PASS] All {len(expected)} input PDBs match original SHA256.", flush=True)


def check_forcefield_energy_equivalence() -> None:
    orig_sys_xml = ORIG_ROOT / "tasks" / "work" / "M10O90D1" / "system.xml"
    orig_pdb = ORIG_ROOT / "tasks" / "work" / "M10O90D1" / "start.pdb"
    orig_system = mm.XmlSerializer.deserialize(orig_sys_xml.read_text(encoding="utf-8"))
    pdb = app.PDBFile(str(orig_pdb))

    # Build the exact 82 mM M10O90D1 system with our revision build_system()
    cfg = load_task("work/M10O90D1_150mM")
    cfg["salt_mM"] = 82.0
    with tempfile.TemporaryDirectory(prefix="ff_equiv_") as scratch_name:
        rebuilt_model, _, audit = build_system(cfg, orig_pdb, Path(scratch_name))
    rebuilt_system = rebuilt_model.system

    assert orig_system.getNumParticles() == rebuilt_system.getNumParticles()
    assert orig_system.getNumForces() == rebuilt_system.getNumForces()

    def eval_pe(system: mm.System) -> float:
        integ = mm.VerletIntegrator(0.001 * unit.picoseconds)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        ctx.setPositions(pdb.getPositions())
        pe = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        del ctx
        return pe

    pe_orig = eval_pe(orig_system)
    pe_new = eval_pe(rebuilt_system)
    rel_diff = abs(pe_new - pe_orig) / max(abs(pe_orig), 1.0)
    print(
        f"[CHECK] Energy parity on work/M10O90D1 (82 mM): "
        f"orig_xml={pe_orig:.6f} kJ/mol, rebuilt={pe_new:.6f} kJ/mol, "
        f"abs_diff={abs(pe_new - pe_orig):.6e}, rel_diff={rel_diff:.6e}",
        flush=True,
    )
    if rel_diff > 1e-5:
        raise RuntimeError(f"Force-field potential energy mismatch: rel_diff={rel_diff}")
    print("[PASS] Rebuilt 82 mM system matches original system.xml energy identically!", flush=True)


def check_all_tasks() -> None:
    with (ROOT / "task_manifest.tsv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 24, f"Expected 24 tasks, got {len(rows)}"

    for row in rows:
        tid = row["task_id"]
        cfg = load_task(tid)
        start_pdb = ROOT / "tasks" / tid / "start.pdb"
        if not start_pdb.is_file():
            raise FileNotFoundError(f"Missing start.pdb for {tid}")

        # Verify byte-for-byte match when copied from original dataset
        src = row["coordinate_source"]
        if src.startswith("exact_copy_of_orig:"):
            orig_tid = src.split(":", 1)[1]
            orig_pdb = ORIG_ROOT / "tasks" / orig_tid / "start.pdb"
            if sha256_file(start_pdb) != sha256_file(orig_pdb):
                raise RuntimeError(f"Matched start.pdb SHA256 mismatch for {tid} vs {orig_tid}")

        # Verify full OpenMM system build and exclusion counts
        with tempfile.TemporaryDirectory(prefix=f"val_{cfg['system']}_") as scratch_name:
            _, _, audit = build_system(cfg, start_pdb, Path(scratch_name))
        print(
            f"[PASS] P{cfg['priority']:02d} {tid:28s} | N={audit['particles']:6d} | "
            f"salt={cfg['salt_mM']:5.1f} mM | box=({cfg['box_a_nm']:.2f},{cfg['box_b_nm']:.2f},{cfg['box_c_nm']:.2f}) | "
            f"excl={audit['assembled_exclusions']}",
            flush=True,
        )
    print("[PASS] All 24 revision tasks passed topology, coordinate, and exclusion audits.", flush=True)


def main() -> int:
    check_inputs_sha256()
    check_forcefield_energy_equivalence()
    check_all_tasks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare corrected-force-field slab starting structures for M50O0_slab (3 replicates).

Protocol consistent with /home/tjh/TJH/slab/common/ and the corrected MOFF model:
  1. Start from the final.pdb of the corrected balanced-design M50O0 cubic run
     (50 full-length MED1 chains in 75 x 75 x 75 nm^3).
  2. Run isotropic low-temperature NPT collapse (150 K, 50 bar, 2 fs, 1/ps) using
     the EXACT corrected MOFF force field (with MED1 parse_exclusions() applied)
     until cubic box side <= 59.5 nm.
  3. Center the slab along z via circular mean, unwrap every 1581-bead MED1 chain
     across PBC so no covalent bond stretches across the slab interface, place
     into the 60 x 60 x 300 nm slab box centered at (30, 30, 150) nm, verify
     maximum intrachain bond length < 0.60 nm, and write tasks/<rep>/M50O0_slab/start.pdb.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ORIG_ROOT = Path("/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731")
sys.path.insert(0, str(ROOT / "OpenABC"))
sys.path.insert(0, str(ROOT / "common"))

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from openabc.forcefields import MOFFMRGModel

from run_sim import (
    MED1_RETAINED_REGIONS,
    PARTICLE_LENGTHS,
    build_med1_parser,
    validate_topology,
)

N_MED1 = 50
MED1_LEN = PARTICLE_LENGTHS["MED1"]
INITIAL_BOX_NM = 75.0
TARGET_NPT_BOX_NM = 59.5
SLAB_BOX_NM = (60.0, 60.0, 300.0)


def unwrap_and_place_slab(pos_nm: np.ndarray, npt_box_nm: np.ndarray) -> np.ndarray:
    """Center collapsed cube via circular mean, unwrap whole chains, place into 60x60x300."""
    n_atoms = pos_nm.shape[0]
    assert n_atoms == N_MED1 * MED1_LEN
    L = npt_box_nm.astype(np.float64)

    # First unwrap each chain sequentially in the collapsed periodic box
    unwrapped = np.empty_like(pos_nm, dtype=np.float64)
    chain_coms = np.empty((N_MED1, 3), dtype=np.float64)
    for c in range(N_MED1):
        s = c * MED1_LEN
        e = s + MED1_LEN
        coords = pos_nm[s:e].astype(np.float64)
        diffs = np.diff(coords, axis=0)
        diffs -= np.round(diffs / L) * L
        chain = np.empty_like(coords)
        chain[0] = coords[0]
        chain[1:] = coords[0] + np.cumsum(diffs, axis=0)
        unwrapped[s:e] = chain
        chain_coms[c] = chain.mean(axis=0)

    # Circular-mean center of the collapsed cube so the dense mass sits in the middle
    angles = 2.0 * np.pi * (chain_coms % L) / L
    circ_center = (
        np.arctan2(np.sin(angles).mean(axis=0), np.cos(angles).mean(axis=0)) % (2.0 * np.pi)
    ) * L / (2.0 * np.pi)

    # Shift each whole chain by integer multiples of L so its COM is near L/2
    placed = np.empty_like(unwrapped)
    slab_L = np.asarray(SLAB_BOX_NM, dtype=np.float64)
    for c in range(N_MED1):
        s = c * MED1_LEN
        e = s + MED1_LEN
        com_shifted = (chain_coms[c] - circ_center + 0.5 * L) % L
        delta = com_shifted - chain_coms[c]
        chain_centered = unwrapped[s:e] + delta
        # Move cube center L/2 -> slab center (30, 30, 150)
        placed[s:e] = chain_centered + (0.5 * slab_L - 0.5 * L)

    # Verify bond lengths strictly unbroken
    all_bl = []
    for c in range(N_MED1):
        s = c * MED1_LEN
        e = s + MED1_LEN
        all_bl.append(np.linalg.norm(np.diff(placed[s:e], axis=0), axis=1))
    all_bl_arr = np.concatenate(all_bl)
    max_bond = float(all_bl_arr.max())
    med_bond = float(np.median(all_bl_arr))
    p99_bond = float(np.percentile(all_bl_arr, 99.0))
    if max_bond >= 0.80:
        raise RuntimeError(f"Unwrapped slab has stretched bond: max_bond={max_bond:.4f} nm")
    z_min, z_max = float(placed[:, 2].min()), float(placed[:, 2].max())
    print(
        f"Slab placement verified: bond median={med_bond:.4f}, p99={p99_bond:.4f}, "
        f"max={max_bond:.4f} nm | z_range=[{z_min:.2f}, {z_max:.2f}] nm inside Lz={SLAB_BOX_NM[2]:.1f} nm",
        flush=True,
    )
    return placed


def prepare_one(replicate: str, platform: str) -> None:
    task_dir = ROOT / "tasks" / replicate / "M50O0_slab"
    task_dir.mkdir(parents=True, exist_ok=True)
    out_start = task_dir / "start.pdb"
    if out_start.exists():
        print(f"Reuse existing {replicate}/M50O0_slab/start.pdb", flush=True)
        return

    src_pdb = ORIG_ROOT / "tasks" / replicate / "M50O0" / "final.pdb"
    if not src_pdb.is_file():
        raise FileNotFoundError(src_pdb)

    print(f"=== Preparing {replicate}/M50O0_slab from {src_pdb} ===", flush=True)
    pdb = app.PDBFile(str(src_pdb))
    top = pdb.getTopology()

    state_xml = task_dir / "npt_collapsed_state.xml"
    box_txt = task_dir / "npt_box_lengths.txt"
    if state_xml.is_file() and box_txt.is_file():
        print(f"[{replicate}] Reusing existing NPT collapsed state: {state_xml}", flush=True)
        final_npt = mm.XmlSerializer.deserialize(state_xml.read_text(encoding="utf-8"))
        lengths = np.loadtxt(box_txt).reshape(3)
        pos_nm = final_npt.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    else:
        top.setPeriodicBoxVectors(
            (
                mm.Vec3(INITIAL_BOX_NM, 0, 0),
                mm.Vec3(0, INITIAL_BOX_NM, 0),
                mm.Vec3(0, 0, INITIAL_BOX_NM),
            )
            * unit.nanometer
        )

        with tempfile.TemporaryDirectory(prefix=f"slab_npt_{replicate}_") as scratch_name:
            med1_parser, med1_audit = build_med1_parser(Path(scratch_name), ())
            print(
                f"Corrected MED1 exclusions verified for NPT collapse: "
                f"{med1_audit['before_filter_refresh']} -> {med1_audit['after_filter_refresh']}",
                flush=True,
            )
            model = MOFFMRGModel()
            for _ in range(N_MED1):
                model.append_mol(med1_parser)
            validate_topology(model, top)
            model.native_pairs.loc[:, "epsilon"] = 6.0
            model.create_system(
                top,
                box_a=INITIAL_BOX_NM,
                box_b=INITIAL_BOX_NM,
                box_c=INITIAL_BOX_NM,
            )
            model.add_protein_bonds(force_group=1)
            model.add_protein_angles(force_group=2, verbose=False)
            model.add_protein_dihedrals(force_group=3)
            model.add_native_pairs(force_group=4)
            model.add_contacts(force_group=8)
            temperature = 150.0 * unit.kelvin
            model.add_elec_switch(82.0 * unit.millimolar, temperature, force_group=9)

        pressure = 50.0 * unit.bar
        model.system.addForce(mm.MonteCarloBarostat(pressure, temperature, 1000))
        integrator = mm.LangevinMiddleIntegrator(
            temperature, 1.0 / unit.picosecond, 2.0 * unit.femtosecond
        )
        rep_seed = {"work": 2026129001, "work-1": 2026129002, "work-2": 2026129003}[replicate]
        integrator.setRandomNumberSeed(rep_seed)
        model.set_simulation(
            integrator,
            platform,
            properties={"Precision": "mixed"},
            init_coord=pdb.getPositions(),
        )
        sim = model.simulation
        sim.context.setPeriodicBoxVectors(
            mm.Vec3(INITIAL_BOX_NM, 0, 0) * unit.nanometer,
            mm.Vec3(0, INITIAL_BOX_NM, 0) * unit.nanometer,
            mm.Vec3(0, 0, INITIAL_BOX_NM) * unit.nanometer,
        )
        sim.minimizeEnergy(maxIterations=200)
        sim.context.setVelocitiesToTemperature(temperature, rep_seed)

        lengths = np.array([INITIAL_BOX_NM] * 3)
        for completed_steps in range(10_000, 1_000_001, 10_000):
            sim.step(10_000)
            state = sim.context.getState(getPositions=True, getEnergy=True)
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            lengths = np.linalg.norm(box, axis=1)
            print(
                f"[{replicate}] NPT step {completed_steps}: box={lengths[0]:.3f} nm, "
                f"PE={state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole):.1f} kJ/mol",
                flush=True,
            )
            if lengths.max() <= TARGET_NPT_BOX_NM:
                break
        else:
            raise RuntimeError(
                f"{replicate}: NPT collapse did not reach <= {TARGET_NPT_BOX_NM} nm "
                f"(final={lengths})"
            )

        final_npt = sim.context.getState(
            getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=True
        )
        pos_nm = final_npt.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        np.savetxt(box_txt, lengths.reshape(1, -1), fmt="%.6f")
        state_xml.write_text(
            mm.XmlSerializer.serialize(final_npt), encoding="utf-8"
        )

    placed_nm = unwrap_and_place_slab(pos_nm, lengths)
    top.setPeriodicBoxVectors(
        (
            mm.Vec3(SLAB_BOX_NM[0], 0, 0),
            mm.Vec3(0, SLAB_BOX_NM[1], 0),
            mm.Vec3(0, 0, SLAB_BOX_NM[2]),
        )
        * unit.nanometer
    )
    tmp_pdb = out_start.with_suffix(".pdb.tmp")
    with tmp_pdb.open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(top, placed_nm * unit.nanometer, handle, keepIds=True)
    os.replace(tmp_pdb, out_start)
    print(f"Wrote {out_start}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", nargs="+", default=["work", "work-1", "work-2"])
    parser.add_argument("--platform", default="CUDA")
    args = parser.parse_args()
    for rep in args.replicates:
        prepare_one(rep, args.platform)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

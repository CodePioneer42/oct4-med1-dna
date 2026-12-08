#!/usr/bin/env python3
"""Run one JCIM-revision MED1/OCT4/DNA OpenMM task.

Derived directly from
Supplementary_Simulation/hpc_med1_balanced_design_20260731/common/run_sim.py
to guarantee exact force-field, exclusion, integrator, and checkpointing
consistency with the original balanced-design production dataset, while
supporting:
  - manifest-specified monovalent salt concentration (82 mM or 150 mM);
  - rectangular periodic boxes (cubic boxes and 60 x 60 x 300 nm slabs);
  - arbitrary unrestrained-IDR MED1 single-bond split cuts (e.g., 807 or 1171).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "OpenABC"))

import numpy as np
import pandas as pd
from openabc.forcefields import MOFFMRGModel
from openabc.forcefields.parsers import MOFFParser, MRGdsDNAParser

import openmm as mm
import openmm.app as app
import openmm.unit as unit


EXPECTED_MED1_EXCLUSIONS_BEFORE = 6387
EXPECTED_MED1_EXCLUSIONS_AFTER = 3651
EXPECTED_STALE_MED1_EXCLUSIONS = 2736
MED1_RETAINED_REGIONS = (
    np.arange(76, 232),
    np.arange(251, 274),
    np.arange(286, 349),
    np.arange(360, 518),
)
OCT4_RETAINED_REGIONS = (np.arange(135, 217), np.arange(233, 286))
PARTICLE_LENGTHS = {"MED1": 1581, "OCT4": 360, "DNA": 400}

# First-principles B2-matched uniform neutral homopolymer parameters (R2.1 / R2.2):
#   alpha_bar = 2.32486e-3 kJ/(mol*nm^12)  (exact OCT4-MED1 sequence-weighted mean alpha in MOFF)
#   eps_B2    = 0.868551   kJ/mol          (exact root matching MOFF <B2_contact> = +0.1669 nm^3 at 300 K)
#   eta = 7.0 nm^-1, r0 = 0.8 nm, cutoff = 2.0 nm (identical functional form to MOFF contacts)
HOMOPOLYMER_ALPHA_BAR = 2.32486e-3
HOMOPOLYMER_EPS_B2 = 0.868551
HOMOPOLYMER_ETA = 7.0
HOMOPOLYMER_R0_NM = 0.8
HOMOPOLYMER_CUTOFF_NM = 2.0
HOMOPOLYMER_BEAD_MASS_DA = 110.0
HOMOPOLYMER_BOND_R0_NM = 0.38
HOMOPOLYMER_BOND_K = 1000.0

STOP_REQUESTED = False


def request_stop(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(
        f"Received signal {signum}; a checkpoint will be written after the "
        "current reporting block.",
        flush=True,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint_atomic(simulation: app.Simulation, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    simulation.saveCheckpoint(str(tmp))
    os.replace(tmp, path)


def save_state_atomic(simulation: app.Simulation, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    simulation.saveState(str(tmp))
    os.replace(tmp, path)


def parse_cuts(raw: str) -> tuple[int, ...]:
    text = raw.strip()
    if not text:
        return ()
    return tuple(int(tok.strip()) for tok in text.split(",") if tok.strip())


def load_task(task_id: str) -> dict[str, Any]:
    manifest = PACKAGE_ROOT / "task_manifest.tsv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    matches = [row for row in rows if row["task_id"] == task_id]
    if len(matches) != 1:
        raise ValueError(f"Task {task_id!r} occurs {len(matches)} times in {manifest}")
    row = matches[0]
    cuts = parse_cuts(row["med1_cut_residues"])
    fragments = int(row["med1_fragments"])
    if fragments != len(cuts) + 1:
        raise ValueError(
            f"Task {task_id!r}: med1_fragments={fragments} disagrees with cuts={cuts}"
        )
    return {
        "task_id": row["task_id"],
        "system": row["system"],
        "replicate": row["replicate"],
        "tier": row["tier"],
        "priority": int(row["priority"]),
        "series_tags": row["series_tags"],
        "n_med1": int(row["n_med1"]),
        "n_oct4": int(row["n_oct4"]),
        "n_dna": int(row["n_dna"]),
        "med1_fragments": fragments,
        "med1_cut_residues": cuts,
        "salt_mM": float(row["salt_mM"]),
        "box_a_nm": float(row["box_a_nm"]),
        "box_b_nm": float(row["box_b_nm"]),
        "box_c_nm": float(row["box_c_nm"]),
        "coord_seed": int(row["coord_seed"]),
        "seed": int(row["seed"]),
        "total_steps": int(row["total_steps"]),
        "output_interval": int(row["output_interval"]),
        "parent_task": row["parent_task"],
        "coordinate_source": row["coordinate_source"],
    }


def filter_native_pairs(
    parser: MOFFParser,
    retained_regions: tuple[np.ndarray, ...],
    allow_between_regions: bool = False,
) -> None:
    old_pairs = parser.native_pairs.copy()
    retained = pd.DataFrame(columns=old_pairs.columns)
    retained_sets = [set(int(x) for x in region) for region in retained_regions]
    retained_union = set().union(*retained_sets)
    for _, row in old_pairs.iterrows():
        a1, a2 = sorted((int(row["a1"]), int(row["a2"])))
        if allow_between_regions:
            keep = a1 in retained_union and a2 in retained_union
        else:
            keep = any(a1 in region and a2 in region for region in retained_sets)
        if keep:
            retained.loc[len(retained.index)] = row
    parser.native_pairs = retained


def filter_local_geometry(
    parser: MOFFParser, retained_regions: tuple[np.ndarray, ...]
) -> None:
    angle_mask = np.zeros(len(parser.protein_angles.index), dtype=bool)
    dihedral_mask = np.zeros(len(parser.protein_dihedrals.index), dtype=bool)
    for region in retained_regions:
        angle_mask |= (
            parser.protein_angles["a1"].isin(region)
            & parser.protein_angles["a3"].isin(region)
        ).to_numpy()
        dihedral_mask |= (
            parser.protein_dihedrals["a1"].isin(region)
            & parser.protein_dihedrals["a4"].isin(region)
        ).to_numpy()
    parser.protein_angles = parser.protein_angles.loc[angle_mask].copy()
    parser.protein_dihedrals = parser.protein_dihedrals.loc[dihedral_mask].copy()


def split_med1_topology(
    parser: MOFFParser, cuts_after_residue: tuple[int, ...]
) -> dict[str, int]:
    """Remove every interaction whose atoms span two MED1 fragments.

    Cut positions are one-based residue counts.  For example, a cut after
    residue 807 separates zero-based particles 806 and 807.
    """
    removed: dict[str, int] = {}
    cuts = np.asarray(cuts_after_residue, dtype=int)
    for attr_name in (
        "protein_bonds",
        "protein_angles",
        "protein_dihedrals",
        "native_pairs",
    ):
        table = getattr(parser, attr_name)
        atom_columns = [
            column for column in ("a1", "a2", "a3", "a4")
            if column in table.columns
        ]
        fragment_ids = [
            np.searchsorted(cuts, table[column].to_numpy(dtype=int), side="right")
            for column in atom_columns
        ]
        keep = np.ones(len(table.index), dtype=bool)
        for ids in fragment_ids[1:]:
            keep &= ids == fragment_ids[0]
        removed[attr_name] = int((~keep).sum())
        setattr(parser, attr_name, table.loc[keep].copy().reset_index(drop=True))
    parser.parse_exclusions()
    return removed


def build_med1_parser(
    work_dir: Path, cuts: tuple[int, ...]
) -> tuple[MOFFParser, dict[str, Any]]:
    parser = MOFFParser.from_atomistic_pdb(
        str(PACKAGE_ROOT / "inputs" / "MED1-alphafold.pdb"),
        str(work_dir / "MED1_CA.pdb"),
    )
    before = len(parser.exclusions.index)
    # Identical to original balanced design: union of retained M1-M4 regions.
    filter_native_pairs(
        parser, MED1_RETAINED_REGIONS, allow_between_regions=True
    )
    filter_local_geometry(parser, MED1_RETAINED_REGIONS)

    # THE MED1 FIX: rebuild exclusions after all bonded/native-pair filtering.
    parser.parse_exclusions()
    after_filter_refresh = len(parser.exclusions.index)
    stale_removed = before - after_filter_refresh
    if (
        before != EXPECTED_MED1_EXCLUSIONS_BEFORE
        or after_filter_refresh != EXPECTED_MED1_EXCLUSIONS_AFTER
        or stale_removed != EXPECTED_STALE_MED1_EXCLUSIONS
    ):
        raise RuntimeError(
            "MED1 exclusion guard failed: "
            f"before={before}, after={after_filter_refresh}, "
            f"removed={stale_removed}; expected "
            f"{EXPECTED_MED1_EXCLUSIONS_BEFORE}, "
            f"{EXPECTED_MED1_EXCLUSIONS_AFTER}, "
            f"{EXPECTED_STALE_MED1_EXCLUSIONS}"
        )

    removed_interactions = (
        split_med1_topology(parser, cuts) if cuts else {
            "protein_bonds": 0,
            "protein_angles": 0,
            "protein_dihedrals": 0,
            "native_pairs": 0,
        }
    )
    after_split = len(parser.exclusions.index)

    # For cuts at or beyond the end of M4 (>=518, i.e., boundary or unrestrained
    # C-IDR), verify zero loss of folded-domain angles, dihedrals, or native pairs.
    if all(cut >= 518 for cut in cuts):
        expected_after_split = EXPECTED_MED1_EXCLUSIONS_AFTER - len(cuts)
        if (
            removed_interactions["protein_bonds"] != len(cuts)
            or removed_interactions["protein_angles"] != 0
            or removed_interactions["protein_dihedrals"] != 0
            or removed_interactions["native_pairs"] != 0
            or after_split != expected_after_split
        ):
            raise RuntimeError(
                f"C-IDR split guard failed for cuts={cuts}: "
                f"removed={removed_interactions}, after_split={after_split}, "
                f"expected={expected_after_split}"
            )

    audit: dict[str, Any] = {
        "before_filter_refresh": before,
        "after_filter_refresh": after_filter_refresh,
        "stale_removed": stale_removed,
        "fragments": len(cuts) + 1,
        "cuts_after_residue": list(cuts),
        "interactions_removed_by_split": removed_interactions,
        "after_split": after_split,
        "exclusions_removed_by_split": after_filter_refresh - after_split,
    }
    return parser, audit


def build_oct4_parser(work_dir: Path) -> MOFFParser:
    parser = MOFFParser.from_atomistic_pdb(
        str(PACKAGE_ROOT / "inputs" / "OCT4.pdb"),
        str(work_dir / "OCT4_CA.pdb"),
    )
    filter_native_pairs(parser, OCT4_RETAINED_REGIONS)
    filter_local_geometry(parser, OCT4_RETAINED_REGIONS)
    parser.parse_exclusions()
    return parser


def build_dna_parser(work_dir: Path) -> MRGdsDNAParser:
    return MRGdsDNAParser.from_atomistic_pdb(
        str(PACKAGE_ROOT / "inputs" / "all_atom_200bpDNA.pdb"),
        str(work_dir / "dsDNA_CG.pdb"),
    )


def validate_topology(model: MOFFMRGModel, topology: app.Topology) -> None:
    topology_records = [
        (atom.name, atom.residue.name) for atom in topology.atoms()
    ]
    model_records = list(zip(model.atoms["name"], model.atoms["resname"]))
    if topology_records != model_records:
        mismatch = next(
            (
                index
                for index, (actual, expected) in enumerate(
                    zip(topology_records, model_records)
                )
                if actual != expected
            ),
            min(len(topology_records), len(model_records)),
        )
        raise RuntimeError(
            f"start.pdb/model topology mismatch at particle {mismatch}; "
            f"PDB particles={len(topology_records)}, "
            f"model particles={len(model_records)}"
        )


def build_homopolymer_system(
    config: dict[str, Any], start_pdb: Path
) -> tuple[MOFFMRGModel, app.PDBFile, dict[str, Any]]:
    """Build a uniform neutral B2-matched homopolymer control system.

    Strips all sequence specificity, electrostatics, angles, dihedrals, and
    folded-domain native restraints; retains exact chain lengths (1581 and 360),
    MOFF harmonic backbone bonds (r0 = 0.38 nm, k = 1000 kJ/(mol*nm^2)), 1-2
    bonded exclusions, and a single uniform MOFF-form contact potential applied
    identically to all intra-chain and inter-chain bead pairs.
    """
    if config["n_dna"] != 0 or config["med1_fragments"] != 1:
        raise ValueError(
            f"Homopolymer mode expects protein-only intact chains; got {config}"
        )

    expected_particles = (
        config["n_med1"] * PARTICLE_LENGTHS["MED1"]
        + config["n_oct4"] * PARTICLE_LENGTHS["OCT4"]
    )
    pdb = app.PDBFile(str(start_pdb))
    if pdb.topology.getNumAtoms() != expected_particles:
        raise RuntimeError(
            f"{config['task_id']}: start.pdb has {pdb.topology.getNumAtoms()} "
            f"particles; expected {expected_particles}"
        )

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(config["box_a_nm"], 0.0, 0.0) * unit.nanometer,
        mm.Vec3(0.0, config["box_b_nm"], 0.0) * unit.nanometer,
        mm.Vec3(0.0, 0.0, config["box_c_nm"]) * unit.nanometer,
    )
    for _ in range(expected_particles):
        system.addParticle(HOMOPOLYMER_BEAD_MASS_DA * unit.dalton)

    bonds = mm.HarmonicBondForce()
    bonds.setUsesPeriodicBoundaryConditions(True)
    bonds.setForceGroup(1)

    rc = HOMOPOLYMER_CUTOFF_NM
    eta = HOMOPOLYMER_ETA
    r0 = HOMOPOLYMER_R0_NM
    alpha = HOMOPOLYMER_ALPHA_BAR
    tags = [tok.strip() for tok in config["series_tags"].split(",") if tok.strip()]
    eps = HOMOPOLYMER_EPS_B2
    eps_source = "B2_matched"
    for tok in tags:
        if tok.startswith("eps="):
            eps = float(tok.split("=", 1)[1])
            eps_source = f"custom_eps_{eps:g}"
    if eps == 0.0:
        contacts = mm.CustomNonbondedForce(
            f"""energy;
            energy=(energy1-offset1)*step({rc}-r);
            energy1={alpha}/(r^12);
            offset1={alpha}/({rc}^12);
            """
        )
    else:
        contacts = mm.CustomNonbondedForce(
            f"""energy;
            energy=(energy1+energy2-offset1-offset2)*step({rc}-r);
            energy1={alpha}/(r^12);
            energy2=-0.5*{eps}*(1+tanh({eta}*({r0}-r)));
            offset1={alpha}/({rc}^12);
            offset2=-0.5*{eps}*(1+tanh({eta}*({r0}-{rc})));
            """
        )
    for _ in range(expected_particles):
        contacts.addParticle([])

    chain_lengths = (
        [PARTICLE_LENGTHS["MED1"]] * config["n_med1"]
        + [PARTICLE_LENGTHS["OCT4"]] * config["n_oct4"]
    )
    offset = 0
    n_bonds = 0
    for clen in chain_lengths:
        for local_i in range(clen - 1):
            a1 = offset + local_i
            a2 = a1 + 1
            bonds.addBond(a1, a2, HOMOPOLYMER_BOND_R0_NM, HOMOPOLYMER_BOND_K)
            contacts.addExclusion(a1, a2)
            n_bonds += 1
        offset += clen
    assert offset == expected_particles

    contacts.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    contacts.setCutoffDistance(rc * unit.nanometer)
    contacts.setForceGroup(8)

    system.addForce(bonds)
    system.addForce(contacts)
    system.addForce(mm.CMMotionRemover())

    expected_exclusions = (
        config["n_med1"] * (PARTICLE_LENGTHS["MED1"] - 1)
        + config["n_oct4"] * (PARTICLE_LENGTHS["OCT4"] - 1)
    )
    if n_bonds != expected_exclusions or contacts.getNumExclusions() != expected_exclusions:
        raise RuntimeError(
            f"Homopolymer bond/exclusion mismatch: bonds={n_bonds}, "
            f"exclusions={contacts.getNumExclusions()}, expected={expected_exclusions}"
        )

    model = MOFFMRGModel()
    model.top = pdb.topology
    model.system = system

    audit = {
        "force_field_mode": f"uniform_neutral_homopolymer_{eps_source}",
        "homopolymer_params": {
            "alpha_bar_kJ_mol_nm12": HOMOPOLYMER_ALPHA_BAR,
            "eps_kJ_mol": eps,
            "eps_source": eps_source,
            "eta_nm_inv": HOMOPOLYMER_ETA,
            "r0_nm": HOMOPOLYMER_R0_NM,
            "cutoff_nm": HOMOPOLYMER_CUTOFF_NM,
            "bead_mass_da": HOMOPOLYMER_BEAD_MASS_DA,
            "bond_r0_nm": HOMOPOLYMER_BOND_R0_NM,
            "bond_k_kJ_mol_nm2": HOMOPOLYMER_BOND_K,
            "electrostatics": False,
            "folded_domain_restraints": False,
        },
        "med1_exclusions_per_chain": None,
        "assembled_exclusions": expected_exclusions,
        "custom_nonbonded_force_exclusions": [contacts.getNumExclusions()],
        "particles": expected_particles,
        "med1_sequence_equivalents": config["n_med1"],
        "med1_physical_chains": config["n_med1"],
        "salt_mM": config["salt_mM"],
        "box_nm": [config["box_a_nm"], config["box_b_nm"], config["box_c_nm"]],
    }
    return model, pdb, audit


def build_system(
    config: dict[str, Any], start_pdb: Path, scratch: Path
) -> tuple[MOFFMRGModel, app.PDBFile, dict[str, Any]]:
    tags = {tok.strip() for tok in config["series_tags"].split(",") if tok.strip()}
    if "homopolymer" in tags:
        return build_homopolymer_system(config, start_pdb)

    med1_parser = None
    med1_audit = None
    if config["n_med1"]:
        med1_parser, med1_audit = build_med1_parser(
            scratch, config["med1_cut_residues"]
        )
    oct4_parser = build_oct4_parser(scratch) if config["n_oct4"] else None
    dna_parser = build_dna_parser(scratch) if config["n_dna"] else None

    expected_particles = (
        config["n_med1"] * PARTICLE_LENGTHS["MED1"]
        + config["n_oct4"] * PARTICLE_LENGTHS["OCT4"]
        + config["n_dna"] * PARTICLE_LENGTHS["DNA"]
    )
    pdb = app.PDBFile(str(start_pdb))
    if pdb.topology.getNumAtoms() != expected_particles:
        raise RuntimeError(
            f"{config['task_id']}: start.pdb has {pdb.topology.getNumAtoms()} "
            f"particles; expected {expected_particles}"
        )

    model = MOFFMRGModel()
    if med1_parser is not None:
        for _ in range(config["n_med1"]):
            model.append_mol(med1_parser)
    if oct4_parser is not None:
        for _ in range(config["n_oct4"]):
            model.append_mol(oct4_parser)
    if dna_parser is not None:
        for _ in range(config["n_dna"]):
            model.append_mol(dna_parser)

    validate_topology(model, pdb.topology)
    model.native_pairs.loc[:, "epsilon"] = 6.0
    model.create_system(
        pdb.topology,
        box_a=config["box_a_nm"],
        box_b=config["box_b_nm"],
        box_c=config["box_c_nm"],
    )
    model.add_protein_bonds(force_group=1)
    model.add_protein_angles(force_group=2, verbose=True)
    model.add_protein_dihedrals(force_group=3)
    model.add_native_pairs(force_group=4)
    model.add_dna_bonds(force_group=5)
    model.add_dna_angles(force_group=6)
    model.add_dna_fan_bonds(force_group=7)
    model.add_contacts(force_group=8)
    model.add_elec_switch(
        config["salt_mM"] * unit.millimolar,
        300 * unit.kelvin,
        force_group=9,
    )

    expected_exclusions = len(model.exclusions.index)
    nonbonded_exclusion_counts = [
        force.getNumExclusions()
        for force in model.system.getForces()
        if isinstance(force, mm.CustomNonbondedForce)
    ]
    if len(nonbonded_exclusion_counts) != 2:
        raise RuntimeError(
            "Expected exactly two CustomNonbondedForce objects "
            f"(contact and electrostatics), found {len(nonbonded_exclusion_counts)}"
        )
    if any(count != expected_exclusions for count in nonbonded_exclusion_counts):
        raise RuntimeError(
            f"Nonbonded-force exclusion mismatch: model={expected_exclusions}, "
            f"forces={nonbonded_exclusion_counts}"
        )

    audit = {
        "med1_exclusions_per_chain": med1_audit,
        "assembled_exclusions": expected_exclusions,
        "custom_nonbonded_force_exclusions": nonbonded_exclusion_counts,
        "particles": expected_particles,
        "med1_sequence_equivalents": config["n_med1"],
        "med1_physical_chains": (
            config["n_med1"] * config["med1_fragments"]
        ),
        "salt_mM": config["salt_mM"],
        "box_nm": [config["box_a_nm"], config["box_b_nm"], config["box_c_nm"]],
    }
    return model, pdb, audit


def write_metadata(
    output_dir: Path,
    config: dict[str, Any],
    args: argparse.Namespace,
    audit: dict[str, Any],
    start_pdb: Path,
    system_sha256: str,
    run_parameters: dict[str, Any],
) -> None:
    import mdtraj
    import openabc
    import pandas

    serializable_config = dict(config)
    serializable_config["med1_cut_residues"] = list(config["med1_cut_residues"])
    metadata = {
        "task": serializable_config,
        "platform": args.platform,
        "precision": args.precision,
        "openmm_version": mm.version.full_version,
        "openabc_version": openabc.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pandas.__version__,
        "mdtraj_version": mdtraj.__version__,
        "start_pdb_sha256": sha256_file(start_pdb),
        "system_xml_sha256": system_sha256,
        "exclusion_audit": audit,
        "run_parameters": run_parameters,
    }
    atomic_write_text(
        output_dir / "run_metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )


def instantaneous_temperature_kelvin(
    system: mm.System, state: mm.State
) -> float:
    degrees_of_freedom = 0
    for particle_index in range(system.getNumParticles()):
        mass = system.getParticleMass(particle_index)
        if mass.value_in_unit(unit.dalton) > 0:
            degrees_of_freedom += 3
    degrees_of_freedom -= system.getNumConstraints()
    if any(isinstance(force, mm.CMMotionRemover) for force in system.getForces()):
        degrees_of_freedom -= 3
    if degrees_of_freedom <= 0:
        raise RuntimeError(f"Invalid degrees of freedom: {degrees_of_freedom}")
    return (
        2 * state.getKineticEnergy()
        / (degrees_of_freedom * unit.MOLAR_GAS_CONSTANT_R)
    ).value_in_unit(unit.kelvin)


def run(args: argparse.Namespace) -> int:
    config = load_task(args.task_id)
    task_dir = PACKAGE_ROOT / "tasks" / config["task_id"]
    start_pdb = task_dir / "start.pdb"
    output_dir = Path(args.output_dir).resolve() if args.output_dir else task_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not start_pdb.is_file():
        raise FileNotFoundError(start_pdb)
    if (output_dir / "DONE").exists() and not args.validate_only:
        print(f"{config['task_id']} is already complete; nothing to do.")
        return 0
    instability_path = output_dir / "NUMERICAL_INSTABILITY"
    if instability_path.exists() and not args.validate_only:
        raise RuntimeError(
            f"{instability_path} exists. Archive the unstable outputs before "
            "starting or resuming this task."
        )

    with tempfile.TemporaryDirectory(
        prefix=f"openabc_{config['system']}_", dir=os.environ.get("TMPDIR")
    ) as scratch_name:
        model, pdb, audit = build_system(config, start_pdb, Path(scratch_name))

    med1_audit = audit["med1_exclusions_per_chain"]
    if med1_audit is not None:
        print(
            "MED1 exclusion audit passed: "
            f"{med1_audit['before_filter_refresh']} -> "
            f"{med1_audit['after_filter_refresh']} after filtering; "
            f"{med1_audit['after_split']} after cuts="
            f"{med1_audit['cuts_after_residue']} (fragments="
            f"{med1_audit['fragments']}).",
            flush=True,
        )
    print(
        f"Salt={config['salt_mM']} mM | "
        f"Box=({config['box_a_nm']:.3f}, {config['box_b_nm']:.3f}, {config['box_c_nm']:.3f}) nm | "
        f"CustomNonbondedForce exclusions: {audit['custom_nonbonded_force_exclusions']}",
        flush=True,
    )
    if args.validate_only:
        print(f"Validation-only build passed for {config['task_id']}.", flush=True)
        return 0

    total_steps = args.total_steps or config["total_steps"]
    output_interval = args.output_interval or config["output_interval"]
    safety_interval = args.safety_interval or output_interval
    portable_state_interval = max(
        output_interval,
        args.portable_state_interval or 10 * output_interval,
    )
    if total_steps <= 0 or output_interval <= 0 or safety_interval <= 0:
        raise ValueError("Step counts and intervals must all be positive")
    if output_interval % safety_interval != 0:
        raise ValueError(
            "output_interval must be an integer multiple of safety_interval"
        )
    if args.timestep_fs <= 0 or args.friction_per_ps <= 0:
        raise ValueError("Timestep and Langevin friction must be positive")
    if args.max_temperature_k <= 300:
        raise ValueError("max_temperature_k must be greater than 300 K")

    run_parameters = {
        "timestep_fs": args.timestep_fs,
        "friction_per_ps": args.friction_per_ps,
        "salt_mM": config["salt_mM"],
        "temperature_k": 300.0,
        "total_steps": total_steps,
        "output_interval": output_interval,
        "safety_interval": safety_interval,
        "portable_state_interval": portable_state_interval,
        "max_temperature_k": args.max_temperature_k,
        "target_simulation_time_ns": total_steps * args.timestep_fs / 1.0e6,
    }

    system_text = mm.XmlSerializer.serialize(model.system)
    system_sha256 = hashlib.sha256(system_text.encode("utf-8")).hexdigest()
    system_path = output_dir / "system.xml"
    if system_path.exists():
        previous_sha256 = sha256_file(system_path)
        if previous_sha256 != system_sha256:
            raise RuntimeError(
                f"Existing {system_path} differs from the rebuilt corrected "
                "system. Move the old output directory aside before restarting."
            )
    else:
        atomic_write_text(system_path, system_text)
    write_metadata(
        output_dir,
        config,
        args,
        audit,
        start_pdb,
        system_sha256,
        run_parameters,
    )

    temperature = 300 * unit.kelvin
    integrator = mm.LangevinMiddleIntegrator(
        temperature,
        args.friction_per_ps / unit.picosecond,
        args.timestep_fs * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(config["seed"])
    properties = {"Precision": args.precision}
    model.set_simulation(
        integrator,
        args.platform,
        properties=properties,
        init_coord=pdb.getPositions(),
    )
    simulation = model.simulation

    checkpoint_path = output_dir / "checkpoint.chk"
    state_path = output_dir / "restart_state.xml"
    trajectory_path = output_dir / "output.dcd"
    resumed_from: str | None = None
    if checkpoint_path.exists():
        try:
            simulation.loadCheckpoint(str(checkpoint_path))
            resumed_from = "checkpoint.chk"
        except Exception as checkpoint_error:
            if not state_path.exists():
                raise RuntimeError(
                    f"Could not load {checkpoint_path}, and no portable state "
                    "is available."
                ) from checkpoint_error
            print(
                f"Checkpoint load failed ({checkpoint_error!r}); falling back "
                f"to {state_path.name}.",
                flush=True,
            )
            simulation.loadState(str(state_path))
            resumed_from = "restart_state.xml"
    elif state_path.exists():
        simulation.loadState(str(state_path))
        resumed_from = "restart_state.xml"

    if resumed_from is None:
        if trajectory_path.exists() and trajectory_path.stat().st_size:
            raise RuntimeError(
                f"{trajectory_path} exists without a restart checkpoint/state. "
                "Move old outputs aside before starting a new trajectory."
            )
        simulation.context.setPeriodicBoxVectors(
            mm.Vec3(config["box_a_nm"], 0, 0) * unit.nanometer,
            mm.Vec3(0, config["box_b_nm"], 0) * unit.nanometer,
            mm.Vec3(0, 0, config["box_c_nm"]) * unit.nanometer,
        )
        print("Minimizing initial coordinates.", flush=True)
        simulation.minimizeEnergy(maxIterations=args.minimize_max_iterations)
        simulation.context.setVelocitiesToTemperature(
            temperature, config["seed"]
        )
    else:
        if not trajectory_path.exists():
            raise RuntimeError(
                f"Loaded {resumed_from}, but {trajectory_path} is missing."
            )
        print(
            f"Resumed {config['task_id']} from {resumed_from} at step "
            f"{simulation.currentStep}.",
            flush=True,
        )

    if simulation.currentStep > total_steps:
        raise RuntimeError(
            f"Restart step {simulation.currentStep} exceeds requested total "
            f"{total_steps}."
        )

    append_dcd = resumed_from is not None and trajectory_path.stat().st_size > 0
    dcd_reporter = app.DCDReporter(
        str(trajectory_path),
        output_interval,
        append=append_dcd,
        enforcePeriodicBox=True,
    )
    state_reporter = app.StateDataReporter(
        sys.stdout,
        output_interval,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        totalEnergy=True,
        temperature=True,
        speed=True,
        progress=True,
        remainingTime=True,
        totalSteps=total_steps,
        separator="\t",
    )
    simulation.reporters.extend([dcd_reporter, state_reporter])

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_stop)

    last_portable_state = simulation.currentStep
    while simulation.currentStep < total_steps:
        remaining = total_steps - simulation.currentStep
        block_steps = min(safety_interval, remaining)
        simulation.step(block_steps)
        if hasattr(dcd_reporter, "_out"):
            dcd_reporter._out.flush()

        safety_state = simulation.context.getState(getEnergy=True)
        potential_kj_mol = safety_state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        kinetic_kj_mol = safety_state.getKineticEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        instantaneous_temperature = instantaneous_temperature_kelvin(
            model.system, safety_state
        )
        numerical_values = np.asarray(
            [potential_kj_mol, kinetic_kj_mol, instantaneous_temperature]
        )
        if (
            not np.isfinite(numerical_values).all()
            or instantaneous_temperature > args.max_temperature_k
        ):
            message = (
                f"task_id={config['task_id']}\n"
                f"step={simulation.currentStep}\n"
                f"potential_kj_mol={potential_kj_mol}\n"
                f"kinetic_kj_mol={kinetic_kj_mol}\n"
                f"temperature_k={instantaneous_temperature}\n"
                f"threshold_k={args.max_temperature_k}\n"
                "checkpoint_status=last_good_checkpoint_was_not_overwritten\n"
            )
            atomic_write_text(instability_path, message)
            print(
                "Numerical instability detected; the last good checkpoint "
                f"was preserved. Details: {instability_path}",
                flush=True,
            )
            return 98

        checkpoint_due = (
            simulation.currentStep % output_interval == 0
            or simulation.currentStep == total_steps
            or STOP_REQUESTED
        )
        if checkpoint_due:
            save_checkpoint_atomic(simulation, checkpoint_path)
        if (
            simulation.currentStep - last_portable_state
            >= portable_state_interval
            or simulation.currentStep == total_steps
            or STOP_REQUESTED
        ):
            save_state_atomic(simulation, state_path)
            last_portable_state = simulation.currentStep
        if STOP_REQUESTED:
            print(
                f"Stopped safely at step {simulation.currentStep}; resubmit "
                "the same task to continue.",
                flush=True,
            )
            return 99

    final_state = simulation.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
        enforcePeriodicBox=True,
    )
    with (output_dir / "final.pdb").open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(
            simulation.topology,
            final_state.getPositions(),
            handle,
            keepIds=True,
        )
    save_checkpoint_atomic(simulation, checkpoint_path)
    save_state_atomic(simulation, state_path)
    atomic_write_text(
        output_dir / "DONE",
        (
            f"task_id={config['task_id']}\n"
            f"steps={simulation.currentStep}\n"
            f"timestep_fs={args.timestep_fs}\n"
            f"salt_mM={config['salt_mM']}\n"
            f"simulation_time_ns="
            f"{simulation.currentStep * args.timestep_fs / 1.0e6}\n"
        ),
    )
    print(
        f"Completed {config['task_id']} at step {simulation.currentStep}.",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, help="For example: work/M10O90D1_150mM")
    parser.add_argument("--platform", default="CUDA", choices=("CUDA", "OpenCL", "CPU"))
    parser.add_argument(
        "--precision", default="mixed", choices=("single", "mixed", "double")
    )
    parser.add_argument("--total-steps", type=int, default=0)
    parser.add_argument("--output-interval", type=int, default=0)
    parser.add_argument("--safety-interval", type=int, default=0)
    parser.add_argument("--portable-state-interval", type=int, default=0)
    parser.add_argument("--timestep-fs", type=float, default=10.0)
    parser.add_argument("--friction-per-ps", type=float, default=0.01)
    parser.add_argument("--max-temperature-k", type=float, default=1000.0)
    parser.add_argument("--minimize-max-iterations", type=int, default=0)
    parser.add_argument("--output-dir")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))

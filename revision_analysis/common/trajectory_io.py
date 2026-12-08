"""Shared trajectory loading, PBC contact-network builders, and style constants.

Matches the canonical manuscript definitions in
/home/tjh/TJH/paper_analysis/run_balanced_analysis.py and
/home/tjh/TJH/paper_analysis/run_mechanism_extensions.py.
"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree


ORIG_PACKAGE_ROOT = Path(
    "/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731"
)
REV_PACKAGE_ROOT = Path("/home/tjh/TJH/JCIM_revising/revision_simulations")

REPLICATES: tuple[str, ...] = ("work", "work-1", "work-2")
PRODUCTION_START = 1001
PRODUCTION_END = 5000
STRIDE = 4
SAMPLED_FRAMES: tuple[int, ...] = tuple(range(PRODUCTION_START, PRODUCTION_END + 1, STRIDE))
N_SAMPLED_FRAMES = len(SAMPLED_FRAMES)  # 1,000 frames: 1001, 1005, ..., 4997
PRIMARY_CUTOFF_NM = 1.2

# Exact Avogadro conversion: residues / nm^3 -> mM
NM3_TO_MM = 1000.0 / 0.602214076

# Restrained publication palette strictly matching figure_scripts/publication_style.py & 261012_JCIM_checked
PALETTE = {
    "OCT4": "#1B4965",
    "OCT4_light": "#367FA5",
    "MED1": "#C05A24",
    "MED1_light": "#E29450",
    "ALL": "#222222",
    "DNA": "#4A5568",
    "mixed": "#007C83",
    "ochre": "#9B6D00",
    "neutral": "#505050",
    "ref311": "#6E6E6E",
    "light": "#D0D0D0",
    "Full": "#1B4965",
    "Split2": "#C05A24",
    "M0O100D1": "#1B4965",
    "M10O90D1": "#007C83",
    "M10O90D1-S2": "#C05A24",
    "M20O80D1": "#9B6D00",
    "M50O0D1": "#C05A24",
    "layer_direct": "#2D6A4F",
    "layer_second": "#52B788",
    "layer_third_plus": "#B7E4C7",
    "unlinked": "#D0D0D0",
}

SYSTEM_LABELS = {
    "M0O100D1": "OCT4-only + DNA",
    "M10O90D1": "10% MED1 + DNA (Full)",
    "M10O90D1-S2": "10% MED1 + DNA (Split-2)",
    "M20O80D1": "20% MED1 + DNA",
    "M50O0D1": "MED1-only + DNA (311 mM)",
}


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    system: str
    replicate: str
    n_med1: int
    n_oct4: int
    n_dna: int
    med1_fragments: int
    box_nm: tuple[float, float, float]
    salt_mM: float
    task_dir: Path

    @property
    def is_cubic(self) -> bool:
        return self.box_nm[0] == self.box_nm[1] == self.box_nm[2]

    @property
    def volume_nm3(self) -> float:
        return self.box_nm[0] * self.box_nm[1] * self.box_nm[2]


@dataclass(frozen=True)
class MoleculeLayout:
    n_molecules: int
    n_atoms: int
    mol_ids: tuple[str, ...]
    mol_types: tuple[str, ...]          # "MED1", "OCT4", "DNA"
    parent_med1: np.ndarray             # int32 (-1 if not MED1)
    starts: np.ndarray                  # int32
    stops: np.ndarray                   # int32
    atom_mol: np.ndarray                # int32 per atom -> molecule index
    atom_is_med1: np.ndarray            # bool per atom
    atom_is_oct4: np.ndarray            # bool per atom
    atom_is_protein: np.ndarray         # bool per atom
    atom_is_dna: np.ndarray             # bool per atom
    protein_mol_indices: np.ndarray     # int32
    med1_mol_indices: np.ndarray        # int32
    oct4_mol_indices: np.ndarray        # int32
    dna_mol_indices: np.ndarray         # int32


def load_orig_tasks(systems: Sequence[str] | None = None) -> list[TaskSpec]:
    manifest = ORIG_PACKAGE_ROOT / "task_manifest.tsv"
    allowed = set(systems) if systems is not None else None
    tasks: list[TaskSpec] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if allowed is not None and row["system"] not in allowed:
                continue
            L = float(row["box_nm"])
            tasks.append(
                TaskSpec(
                    task_id=row["task_id"],
                    system=row["system"],
                    replicate=row["replicate"],
                    n_med1=int(row["n_med1"]),
                    n_oct4=int(row["n_oct4"]),
                    n_dna=int(row["n_dna"]),
                    med1_fragments=int(row["med1_fragments"]),
                    box_nm=(L, L, L),
                    salt_mM=82.0,
                    task_dir=ORIG_PACKAGE_ROOT / "tasks" / row["task_id"],
                )
            )
    return tasks


def load_rev_tasks(systems: Sequence[str] | None = None) -> list[TaskSpec]:
    manifest = REV_PACKAGE_ROOT / "task_manifest.tsv"
    allowed = set(systems) if systems is not None else None
    tasks: list[TaskSpec] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if allowed is not None and row["system"] not in allowed:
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
                    box_nm=(
                        float(row["box_a_nm"]),
                        float(row["box_b_nm"]),
                        float(row["box_c_nm"]),
                    ),
                    salt_mM=float(row["salt_mM"]),
                    task_dir=REV_PACKAGE_ROOT / "tasks" / row["task_id"],
                )
            )
    return tasks


def load_molecule_layout(task_dir: Path) -> MoleculeLayout:
    map_path = task_dir / "molecule_map.tsv"
    mol_ids: list[str] = []
    mol_types: list[str] = []
    parents: list[int] = []
    starts: list[int] = []
    stops: list[int] = []
    with map_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            mol_ids.append(row["molecule_id"])
            mol_types.append(row["molecule_type"])
            p = row["parent_med1"].strip()
            parents.append(int(p) if p else -1)
            starts.append(int(row["particle_start"]))
            stops.append(int(row["particle_stop_exclusive"]))

    n_mol = len(mol_ids)
    starts_arr = np.asarray(starts, dtype=np.int32)
    stops_arr = np.asarray(stops, dtype=np.int32)
    n_atoms = int(stops_arr[-1])
    atom_mol = np.empty(n_atoms, dtype=np.int32)
    atom_is_med1 = np.zeros(n_atoms, dtype=bool)
    atom_is_oct4 = np.zeros(n_atoms, dtype=bool)
    atom_is_dna = np.zeros(n_atoms, dtype=bool)
    for idx, (s, e, mtype) in enumerate(zip(starts_arr, stops_arr, mol_types)):
        atom_mol[s:e] = idx
        if mtype == "MED1":
            atom_is_med1[s:e] = True
        elif mtype == "OCT4":
            atom_is_oct4[s:e] = True
        elif mtype == "DNA":
            atom_is_dna[s:e] = True
        else:
            raise ValueError(f"Unknown molecule_type: {mtype}")

    atom_is_protein = atom_is_med1 | atom_is_oct4
    protein_mols = np.asarray(
        [i for i, t in enumerate(mol_types) if t in ("MED1", "OCT4")], dtype=np.int32
    )
    med1_mols = np.asarray(
        [i for i, t in enumerate(mol_types) if t == "MED1"], dtype=np.int32
    )
    oct4_mols = np.asarray(
        [i for i, t in enumerate(mol_types) if t == "OCT4"], dtype=np.int32
    )
    dna_mols = np.asarray(
        [i for i, t in enumerate(mol_types) if t == "DNA"], dtype=np.int32
    )
    return MoleculeLayout(
        n_molecules=n_mol,
        n_atoms=n_atoms,
        mol_ids=tuple(mol_ids),
        mol_types=tuple(mol_types),
        parent_med1=np.asarray(parents, dtype=np.int32),
        starts=starts_arr,
        stops=stops_arr,
        atom_mol=atom_mol,
        atom_is_med1=atom_is_med1,
        atom_is_oct4=atom_is_oct4,
        atom_is_protein=atom_is_protein,
        atom_is_dna=atom_is_dna,
        protein_mol_indices=protein_mols,
        med1_mol_indices=med1_mols,
        oct4_mol_indices=oct4_mols,
        dna_mol_indices=dna_mols,
    )


def build_contact_edges(
    wrapped_pos_nm: np.ndarray,
    box_nm: tuple[float, float, float],
    atom_mol: np.ndarray,
    cutoff_nm: float = PRIMARY_CUTOFF_NM,
) -> np.ndarray:
    """Return sorted unique undirected molecule contact edges (m1 < m2) under PBC."""
    tree = cKDTree(wrapped_pos_nm, boxsize=box_nm)
    pairs = tree.query_pairs(r=cutoff_nm, output_type="ndarray")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int32)
    m1 = atom_mol[pairs[:, 0]]
    m2 = atom_mol[pairs[:, 1]]
    inter = m1 != m2
    if not np.any(inter):
        return np.empty((0, 2), dtype=np.int32)
    u = np.minimum(m1[inter], m2[inter])
    v = np.maximum(m1[inter], m2[inter])
    # Encode pair as 64-bit key for fast deduplication
    keys = (u.astype(np.int64) << 32) | v.astype(np.int64)
    uniq = np.unique(keys)
    out = np.empty((len(uniq), 2), dtype=np.int32)
    out[:, 0] = (uniq >> 32).astype(np.int32)
    out[:, 1] = (uniq & 0xFFFFFFFF).astype(np.int32)
    return out


def dna_shortest_path_layers(
    n_molecules: int,
    edges: np.ndarray,
    dna_mol_index: int,
) -> np.ndarray:
    """Return shortest-path distance from DNA node (-1 = unlinked, 0 = DNA, 1 = direct, 2 = 2nd, >=3 = 3rd+)."""
    adj: list[list[int]] = [[] for _ in range(n_molecules)]
    for u, v in edges:
        ui = int(u)
        vi = int(v)
        adj[ui].append(vi)
        adj[vi].append(ui)

    dist = np.full(n_molecules, -1, dtype=np.int32)
    dist[dna_mol_index] = 0
    q: deque[int] = deque([dna_mol_index])
    while q:
        cur = q.popleft()
        nd = dist[cur] + 1
        for nxt in adj[cur]:
            if dist[nxt] == -1:
                dist[nxt] = nd
                q.append(nxt)
    return dist

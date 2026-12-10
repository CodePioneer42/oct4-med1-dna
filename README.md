# OCT4–MED1–DNA: Reproducibility Materials

Materials for **Polymer Connectivity of MED1 Shapes the Spatial Organization of
DNA-Associated Protein Assemblies** (revised JCIM manuscript). The reference
figures are the 19 final manuscript PDFs: **Figures 1–4**, **Figures S1–S14**,
and the **TOC graphic**, preserved byte-for-byte in
[`reference_figures/`](reference_figures/).

| Material | Location |
| --- | --- |
| OCT4, MED1, and 200-bp DNA input structures | `simulation/inputs/` |
| Uncompressed initial coordinates and serialized OpenMM systems for the baseline composition series (45 protein tasks + 3 DNA-only controls) | `simulation/tasks/` and `simulation/dna_only/` |
| Uncompressed initial coordinates, serialized OpenMM systems, and scripts for the 13 revised-manuscript control groups (29 tasks: 141.70 mM pure MED1 ±DNA, MED1 direct-coexistence slab, 150 mM salt controls, 2× volume control, S2(518) and S2(1171) cleavage variants, and EV-null homopolymer controls) | `simulation/revision/` |
| System construction, simulation code, and OpenABC/MOFF force-field parameters | `simulation/common/`, `simulation/scripts/`, `simulation/OpenABC/`, `simulation/revision/common/`, `simulation/revision/scripts/` |
| Trajectory analysis and plotting code for main figures (Figs. 1–4), SI figures (Figs. S1–S14), and TOC | `analysis/` |
| Revision control analysis scripts and derived CSV/JSON tables (accessible-volume radial density, system size, convergence/exchange/cutoffs, cross-cluster OCT4 bridging, 150 mM salt, EV homopolymer null models, and MED1 slab/concentration controls) | `revision_analysis/` |
| Derived figure source tables, snapshot selections, and $R_g$ distributions | `analysis/outputs/tables/`, `data/` |
| Sparse coordinate frames used for rendered simulation snapshots (baseline + revision) | Selected `output.dcd` + `trajectory_frames.json` under `simulation/tasks/`, `simulation/revision/tasks/`, and `simulation/dna_only/`; slab start/final PDBs under `simulation/revision/tasks/work/M50O0_slab/` |
| Data-to-figure map and metric definitions | [`docs/FIGURE_MAP.md`](docs/FIGURE_MAP.md) |
| Checksums and release validation | `SHA256SUMS`, `simulation/input_manifest.json`, `scripts/check_release.py` |

## Simulation groups (Table S1)

All **27 coarse-grained simulation groups** reported in Table S1 of the
Supporting Information are included:

- **Baseline series (`simulation/dna_only/` and `simulation/tasks/`)**: protein-free
  200-bp DNA (`1 DNA`), DNA-free and +DNA OCT4–MED1 composition mixtures
  (`OCT4-only` through `50% MED1`), and midpoint cleavage `S2(807)` (`M10O90-S2`,
  `M10O90D1-S2`). The earlier 311.15 mM pure-MED1 directories (`M50O0`,
  `M50O0D1`) remain in `simulation/tasks/` for backward compatibility with
  baseline provenance, while all revised manuscript analyses use the
  concentration-matched 141.70 mM pure-MED1 groups below.
- **Revised control & concentration-matched series (`simulation/revision/tasks/`)**:
  - `M50O0_142mM` and `M50O0D1_142mM` ($3 \times 5~\mu$s each; 50 MED1 chains at 141.70 mM)
  - `M50O0_slab` ($1 \times 5~\mu$s; 50 MED1 chains in a $60 \times 60 \times 300$~nm direct-coexistence box)
  - `M10O90D1-S2_c518` and `M10O90D1-S2_c1171` ($3 \times 5~\mu$s each; cleavage variants S2(518) and S2(1171))
  - `M0O100D1_150mM`, `M10O90D1_150mM`, and `M10O90D1-S2_150mM` ($3 \times 5~\mu$s each; physiological 150 mM salt controls)
  - `2x_M10O90D1` ($3 \times 5~\mu$s; doubled-volume system-size control with 20 MED1, 180 OCT4, 1 DNA)
  - `M0O100_ev`, `M10O90_ev`, `M25O75_ev`, and `M50O50_ev` ($1 \times 1.5~\mu$s each; purely repulsive excluded-volume homopolymer controls)

## Reproduce the figures and verify inputs

Create the analysis environment from `environment.yml`, then verify all
released checksums and run the unit tests:

```bash
conda env create -f environment.yml
conda activate oct4-med1-reproduce
python scripts/check_release.py
python -m unittest discover -s tests
```

Main and supplementary plotting scripts reside in `analysis/`:

- `analysis/plot_reframed_figures.py` — Figures 1–4
- `analysis/plot_reframed_supplementary.py` — Figures S1–S3, S5, S6, S8, S9, and S14
- `analysis/plot_streamlined_si_figures.py` — Figures S4 and S10–S13
- `revision_analysis/R2_3_slab_and_conc/plot_slab_analysis.py` — Figure S7
- `analysis/plot_academic_toc.py` — TOC graphic

PyMOL must be on `PATH` to re-render 3D snapshots from the included sparse
`output.dcd` files, and **Nimbus Sans** (`fonts-urw-base35` on Debian/Ubuntu)
is used for manuscript typography.

## Scope of the coordinates and source data

Every task directory contains the runnable initial coordinates (`start.pdb`),
serialized OpenMM system (`system.xml`), topology map (`molecule_map.tsv`),
recorded production metadata (`run_metadata.json`), and entry-point script
(`run.sh`). For tasks displayed in rendered snapshots, the exact displayed
coordinate frames are stored in sparse `output.dcd` files with 1-based original
frame indices recorded in `trajectory_frames.json` (and `start.pdb`/`final.pdb`
for the slab). Full multi-gigabyte production trajectories (5,000 frames per
5-µs run) are omitted due to repository size limits; all framewise and
replicate-averaged derived data tables used to generate the figures are
provided in `analysis/outputs/tables/` and `revision_analysis/*/tables/`.

## Run directly from a simulation directory

Each task directory can be validated or run directly:

```bash
cd simulation/revision/tasks/work/M10O90D1-S2_c518
bash run.sh --validate-only
bash run.sh --steps 1000 --platform CUDA
```

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for structure provenance
and the preserved OpenABC license. Cite the manuscript title and the exact Git
commit used for a reproduction.

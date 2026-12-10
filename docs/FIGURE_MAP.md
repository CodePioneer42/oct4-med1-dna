# Data-to-Figure Map

The reference figures are preserved in `reference_figures/` (Figures 1–4,
Figures S1–S14 in sequential manuscript order, and TOC). Unless prefixed with
`revision_analysis/`, table paths below are relative to
`analysis/outputs/tables/`.

| Figure | Plotting script / function | Principal numeric or molecular inputs |
| --- | --- | --- |
| 1 | `analysis/plot_reframed_figures.py` (`plot_figure1`) | `balanced_cluster_repeat.csv`, `balanced_frame_repeat.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv`, `system_design.csv`, `selected_142mM_snapshots.json`; OCT4/MED1 PDBs; Fig. 1B PyMOL assets; selected snapshots |
| 2 | `analysis/plot_reframed_figures.py` (`plot_figure2`) | `balanced_frame_repeat.csv`, `balanced_paired.csv`, `DNA_conformation_with_D1_by_replicate.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv` |
| 3 | `analysis/plot_reframed_figures.py` (`plot_figure3`) | `revision_analysis/R1_1_radial_density/tables/r1_1_radial_profiles_group.csv`, `r1_1_scalar_summary_by_replicate.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_f_linked_radial_group.csv`, `r2_3_pure_med1_by_replicate.csv`; selected DNA-linked snapshots |
| 4 | `analysis/plot_reframed_figures.py` (`plot_figure4`) | `revision_analysis/R1_1_radial_density/tables/r1_1_radial_profiles_group.csv`, `r1_1_scalar_summary_by_replicate.csv`, `revision_analysis/R1_4_bridging/tables/r1_4_c1171_f_linked_radial_group.csv`, `r1_4_c1171_layers_reach_by_replicate.csv`, `split_c518_c1171_radial_profiles_group.csv`, `selected_split_snapshots.json`; Full, S2(518), S2(807), and S2(1171) snapshots |
| S1 | `analysis/plot_reframed_supplementary.py` (`plot_med1_plddt`) | AlphaFold pLDDT confidence values from `simulation/inputs/MED1-alphafold.pdb` |
| S2 | `analysis/plot_reframed_supplementary.py` (`plot_cutoff_sensitivity`) | `balanced_cluster_repeat.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv`, `system_design.csv` |
| S3 | `analysis/plot_reframed_supplementary.py` (`plot_med1_partner_composition`) | `balanced_framewise_network_contacts_DNA.csv`, `revision_analysis/R2_1_2_null_models/tables/ev_homopolymer_vs_moff_comparison.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv` |
| S4 | `analysis/plot_streamlined_si_figures.py` (`plot_s10_ev_homopolymer`) | `revision_analysis/R2_1_2_null_models/tables/ev_homopolymer_vs_moff_comparison.csv`, `r2_1_2_null_models_group.csv`, `balanced_cluster_group.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv`, `rg_distributions_moff_vs_ev.npz` |
| S5 | `analysis/plot_reframed_supplementary.py` (`plot_composition_diagnostics`) | `s4_displayed_snapshots.csv`, `selected_s4_revision_snapshots.json`; sparse representative snapshots for all 26 cubic simulation systems in Table S1 |
| S6 | `analysis/plot_reframed_supplementary.py` (`plot_contact_type_and_residue_profiles`) | `balanced_frame_repeat.csv`, `balanced_site_profiles_group_summary.csv`, `system_design.csv` |
| S7 | `revision_analysis/R2_3_slab_and_conc/plot_slab_analysis.py` | `revision_analysis/R2_3_slab_and_conc/tables/slab_z_profiles_windows.csv`, `slab_window_summary.csv`, `slab_metadata.json`; `simulation/revision/tasks/work/M50O0_slab/{start,final}.pdb` |
| S8 | `analysis/plot_reframed_supplementary.py` (`plot_dna_neighborhood_composition`) | `balanced_framewise_network_contacts_DNA.csv`, `revision_analysis/R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv` |
| S9 | `analysis/plot_reframed_supplementary.py` (`plot_chain_continuity_diagnostics`) | `mechanism_repeat.csv`, `balanced_cluster_repeat.csv`, `balanced_framewise_network_contacts_DNA.csv`, `system_design.csv` |
| S10 | `analysis/plot_streamlined_si_figures.py` (`plot_s12_species_radial_and_cterm_bridging`) | `revision_analysis/R1_1_radial_density/tables/r1_1_radial_profiles_group.csv`, `revision_analysis/R1_4_bridging/tables/r1_4_c1171_layers_reach_by_replicate.csv`, `r1_4_bridging_by_replicate.csv` |
| S11 | `analysis/plot_streamlined_si_figures.py` (`plot_s13_salt_150mM`) | `revision_analysis/R1_5_salt_sensitivity/tables/r1_5_radial_profiles_group.csv`, `r1_5_scalar_summary_by_replicate.csv` |
| S12 | `analysis/plot_streamlined_si_figures.py` (`plot_s11_convergence_exchange_cutoff`) | `revision_analysis/R1_3_convergence/tables/r1_3_traces_100ns_group.csv`, `r1_3_exchange_by_replicate.csv`, `r1_3_cutoff_sensitivity_by_replicate.csv` |
| S13 | `analysis/plot_streamlined_si_figures.py` (`plot_s14_system_size`) | `revision_analysis/R1_2_system_size/tables/r1_2_size_radial_group.csv`, `r1_2_size_scalar_by_replicate.csv`, `revision_analysis/R1_1_radial_density/tables/r1_1_radial_profiles_group.csv`, `r1_1_scalar_summary_by_replicate.csv` |
| S14 | `analysis/plot_reframed_supplementary.py` (`plot_protein_charge_distribution`) | Charges extracted from `simulation/tasks/work/M10O90D1/system.xml`, `molecule_map.tsv`, and input protein PDBs |
| TOC | `analysis/plot_academic_toc.py` (`plot_toc`) | `mechanism_framewise.csv`, `trajectory_manifest.csv`, selected OCT4-only and Full/S2(807) DNA-linked snapshots |

## Key metric definitions

- Production statistics use 1,000 frames per trajectory (1.001–4.997 µs at 4-ns
  intervals) across three independent trajectories ($n = 3$) for all primary and
  control MOFF cubic simulations; single-replicate EV-null controls use the
  0.5–1.5 µs steady state with four 0.25-µs block uncertainties.
- Accessible-volume radial enrichment $g_{\mathrm{all}}(r) = ho_{\mathrm{all}}(r)/ho_{\mathrm{bulk}}$
  uses framewise instantaneous shell volumes around the curved 200-bp duplex
  evaluated on a jittered $80^3$ periodic grid, independently of the DNA-linked
  residue fraction $f_{\mathrm{linked}}(r) = N_{\mathrm{linked}}(r)/N_{\mathrm{all}}(r)$.
- Direct cross-cluster OCT4 bridging counts the fraction of MED1 chains or
  fragments simultaneously contacting ($\mathrm{distance} < 1.2$~nm) beads from
  $\geq 2$ distinct OCT4-only connected components.

# Revision Control Analyses

Self-contained analysis scripts and derived numerical tables supporting the
revised JCIM manuscript (**Figures 1–4** and **Figures S1–S14**).

## Directory Structure

- `common/`: Reusable trajectory I/O, canonical 1,000-frame sampling grid (`1001..4997`, 4-ns stride), periodic contact-graph and DNA-layer builders, and shared figure styling.
- `R1_1_radial_density/`: Accessible-volume-normalized all-residue radial enrichment $g_{\mathrm{all}}(r)$ (jittered $80^3$ periodic grid), DNA-linked residue fraction $f_{\mathrm{linked}}(r)$, and Full vs. S2(807) species-resolved comparisons (**Figures 3A, 4B, and S10A,B**).
- `R1_2_system_size/`: Doubled-volume ($2\times$) system-size control (`2x_M10O90D1`, 20 MED1, 180 OCT4, 1 DNA, $L = 104.156$~nm, $n = 3 \times 5~\mu$s) verifying invariance of core–periphery stratification, $f_{\mathrm{linked}}(r)$, and OCT4 bridging (**Figure S13**).
- `R1_3_convergence/`: Full 0–5~$\mu$s equilibration traces (100-ns windows), consecutive 1-$\mu$s block averages, single-chain reversible exchange transitions (4-ns stride), and 1.0/1.2/1.4~nm contact-cutoff sensitivity across Full vs. S2(807) (**Figure S12**).
- `R1_4_bridging/`: Direct OCT4-only component bridging ($\geq 2$ distinct OCT4 clusters), cross-cluster vs. intracluster pair decomposition, fragment-resolved DNA anchoring (F1 vs. F2), and three-site cleavage scaling across Full, S2(518), S2(807), and S2(1171) (**Figures 4 and S10C,D**).
- `R1_5_salt_sensitivity/`: Physiological 150~mM monovalent-salt triad (`OCT4-only`, `10%-MED1 Full`, `10%-MED1 S2(807)` + DNA; $n = 3 \times 5~\mu$s each) demonstrating majority indirect OCT4 recruitment and preserved core–periphery stratification and cleavage disconnection (**Figure S11**).
- `R2_1_2_null_models/`: Parameter-free, purely repulsive excluded-volume homopolymer controls (`*_ev`, $\varepsilon = 0$, $q = 0$, 1,581-mer and 360-mer at 141.70~mM) isolating generic polymer chain-length overlap and non-preferential mixing baselines (**Figures S3 and S4**).
- `R2_3_slab_and_conc/`: 5-$\mu$s direct-coexistence slab simulation of 50 intact full-length MED1 chains (`M50O0_slab`, **Figure S7**) and concentration-matched 141.70~mM pure-MED1 simulations ($\pm$DNA, $n = 3 \times 5~\mu$s each; **Figures 1–3, S2–S5, and S8**).

## Canonical Data Sources

- **Baseline composition & midpoint-cleavage tasks**: `simulation/tasks/` and `simulation/dna_only/`
- **Revised control & concentration-matched tasks**: `simulation/revision/tasks/`
- **Statistical unit**: Independent trajectory ($n = 3$ for all MOFF cubic simulations; 4 consecutive 0.25-$\mu$s steady-state blocks for single-replicate EV-null controls).

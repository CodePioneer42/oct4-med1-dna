# JCIM Revision Simulations (P0 + P1, 8 Systems × 3 Replicates = 24 Trajectories)

This directory contains the self-contained additional simulation suite for the *Journal of Chemical Information and Modeling* (JCIM) major revision, maintaining strict force-field, exclusion, topology, coordinate-matching, and integrator parity with `/home/tjh/TJH/Supplementary_Simulation/hpc_med1_balanced_design_20260731/`.

## Consistency Guarantees

- **Identical inputs & OpenABC 1.0.7**: Copied verbatim from `hpc_med1_balanced_design_20260731/` and verified against `ORIG_INPUT_SHA256SUMS`.
- **Identical MOFF + MRG force field & MED1 exclusion fix**: Retains exact M1–M4 (`77–232, 252–274, 287–349, 361–518`) and OCT4 POU (`136–217, 234–286`) restraints, `native_pairs.epsilon = 6.0`, refreshed `parse_exclusions()` (`6,387 -> 3,651` per Full MED1, `3,650` per Split-2 / Split-2_c1171 with `0` folded-domain restraints removed), and identical `LangevinMiddleIntegrator(300 K, 0.01 ps^-1, 10 fs)` for `5 µs` (`500,000,000` steps, `1 ns` DCD output, `CUDA mixed`).
- **Byte-for-byte matched initial coordinates & seeds**: All salt (`150 mM`) and alternative-cleavage (`c1171`) controls copy the exact `start.pdb` and dynamics `seed` of their parent balanced-design trajectories.
- **Concentration-matched pure MED1 & 2× box**: Exact `141.699334 mM` residue concentration (`M50O0_142mM`: `L = 97.482927 nm`; `2x_M10O90D1`: `L = 104.155644 nm`).
- **Corrected-FF Slab (`M50O0_slab`)**: Initiated from corrected `M50O0/final.pdb` via corrected-FF NPT collapse (`150 K, 50 bar -> <= 59.5 nm`), whole-chain PBC unwrapping, and centered placement into `60 × 60 × 300 nm`.

## Priority Queue Schedule

Workers dynamically claim the highest-priority unfinished task from `priority_queue.txt` across GPUs 0–3:
1. **Wave 1 (Pri 1–4, decision-gating first replicates)**: `work/M10O90D1_150mM`, `work/M10O90D1-S2_150mM`, `work/M50O0_142mM`, `work/M50O0_slab` (1 µs early check possible within 3.5–5 hours!).
2. **Wave 2 (Pri 5–15, fast 13–17 h jobs + remaining Wave-1 pairs)**: `M0O100D1_150mM`, `M10O90D1-S2_c1171`, `work/M50O0D1_142mM`, and replicates `work-1`/`work-2` of all 150 mM and `c1171` systems.
3. **Wave 3 (Pri 16–21, medium 26 h jobs)**: remaining `work-1`/`work-2` replicates of `M50O0_142mM`, `M50O0D1_142mM`, and `M50O0_slab`.
4. **Wave 4 (Pri 22–24, longest 32 h jobs)**: `2x_M10O90D1` (`work`, `work-1`, `work-2`).

## Commands

- Check live status:
  ```bash
  python3 /home/tjh/TJH/JCIM_revising/revision_simulations/scripts/status.py
  ```
- Launch/resume all 4 GPU workers:
  ```bash
  bash /home/tjh/TJH/JCIM_revising/revision_simulations/scripts/launch_all_gpus.sh
  ```
- Inspect worker logs:
  ```bash
  tail -n 30 /home/tjh/TJH/JCIM_revising/revision_simulations/logs/gpu*_worker.log
  ```

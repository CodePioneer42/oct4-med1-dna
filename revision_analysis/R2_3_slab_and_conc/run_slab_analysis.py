#!/usr/bin/env python3
"""Basic slab coexistence analysis for work/M50O0_slab (50 full-length MED1, 60x60x300 nm, 5 us).

Computes standard coarse-grained slab observables:
  1. Periodic-centered z-axis residue density profiles rho(z, t) (mM and mg/mL)
     across 0-5 us (stride 5 ns + t=0 start.pdb -> 1,001 frames) for 2D kymograph
     and time-window averages (0-0.05, 0.5-1, 1-2, 2-3, 3-4, 4-5 us).
  2. Uncentered (lab-frame) late-time profile (4-5 us) to verify absence of
     circular-mean alignment bias once dispersed.
  3. Core (|z| <= 30 nm) vs. dilute (|z| >= 100 nm) concentration traces,
     slab-to-dilute contrast ratio, circular phase order parameter R_z = |<exp(i*2pi*z/Lz)>|,
     and chain-COM z-spread vs. uniform expectation (Lz / sqrt(12) = 86.60 nm).
  4. Single-chain radius of gyration Rg(t) of the 50 MED1 chains (unwrapped across PBC).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import MDAnalysis as mda
import numpy as np
import pandas as pd

TASK_DIR = Path("/home/tjh/TJH/JCIM_revising/revision_simulations/tasks/work/M50O0_slab")
OUT_DIR = Path(__file__).resolve().parent
TABLES_DIR = OUT_DIR / "tables"

NA = 6.02214076e23
BEADS_PER_NM3_TO_MM = 1.0e24 / NA * 1.0e3  # 1660.539067 mM / (bead/nm^3)
LX_NM, LY_NM, LZ_NM = 60.0, 60.0, 300.0
N_CHAINS = 50
CHAIN_LEN = 1581
N_BEADS = N_CHAINS * CHAIN_LEN

N_BINS = 100
DZ_NM = LZ_NM / N_BINS  # 3.0 nm
BIN_EDGES = np.linspace(-LZ_NM / 2.0, LZ_NM / 2.0, N_BINS + 1)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
BIN_VOL_NM3 = LX_NM * LY_NM * DZ_NM

CORE_HALF_NM = 30.0
DILUTE_MIN_NM = 100.0
STRIDE_FRAMES = 5  # 5 ns stride (1,000 DCD frames + t=0 start.pdb)


def get_chain_mass_kda(system_xml: Path) -> float:
    tree = ET.parse(system_xml)
    masses = [float(p.attrib["mass"]) for p in tree.getroot().findall("./Particles/Particle")]
    assert len(masses) == N_BEADS
    return sum(masses[:CHAIN_LEN]) / 1000.0


def circular_center_z(z_nm: np.ndarray, lz: float) -> tuple[float, float]:
    theta = (2.0 * np.pi / lz) * z_nm
    c = float(np.mean(np.cos(theta)))
    s = float(np.mean(np.sin(theta)))
    r_order = float(np.hypot(c, s))
    angle = float(np.arctan2(s, c))
    z_center = (angle / (2.0 * np.pi)) * lz
    if z_center < 0.0:
        z_center += lz
    return z_center, r_order


def shift_periodic_centered(z_nm: np.ndarray, z_center: float, lz: float) -> np.ndarray:
    return np.mod(z_nm - z_center + 0.5 * lz, lz) - 0.5 * lz


def mean_single_chain_rg_nm(pos_nm: np.ndarray, box_nm: np.ndarray) -> float:
    rgs = np.empty(N_CHAINS, dtype=np.float64)
    for ci in range(N_CHAINS):
        c = pos_nm[ci * CHAIN_LEN : (ci + 1) * CHAIN_LEN]
        diffs = np.diff(c, axis=0)
        diffs -= np.round(diffs / box_nm) * box_nm
        uw = np.empty_like(c)
        uw[0] = c[0]
        uw[1:] = c[0] + np.cumsum(diffs, axis=0)
        uw -= uw.mean(axis=0)
        rgs[ci] = np.sqrt(np.mean(np.sum(uw * uw, axis=1)))
    return float(rgs.mean())


def analyze_frame(
    pos_nm: np.ndarray,
    time_ns: float,
    box_nm: np.ndarray,
    res_mM_to_mg_mL: float,
    compute_rg: bool,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    z_raw = np.mod(pos_nm[:, 2], LZ_NM)
    z_center, r_order_beads = circular_center_z(z_raw, LZ_NM)
    z_cen = shift_periodic_centered(z_raw, z_center, LZ_NM)
    z_lab = np.mod(z_raw + 0.5 * LZ_NM, LZ_NM) - 0.5 * LZ_NM

    # Chain COM z-positions (unwrapped per chain along z)
    chain_z = np.empty(N_CHAINS, dtype=np.float64)
    for ci in range(N_CHAINS):
        zc = z_raw[ci * CHAIN_LEN : (ci + 1) * CHAIN_LEN]
        dz = np.diff(zc)
        dz -= np.round(dz / LZ_NM) * LZ_NM
        uw_z = zc[0] + np.concatenate(([0.0], np.cumsum(dz)))
        chain_z[ci] = np.mod(uw_z.mean(), LZ_NM)
    _, r_order_chains = circular_center_z(chain_z, LZ_NM)
    chain_z_cen = shift_periodic_centered(chain_z, z_center, LZ_NM)
    z_com_std = float(np.std(chain_z_cen))

    counts_cen, _ = np.histogram(z_cen, bins=BIN_EDGES)
    rho_cen_mM = counts_cen * (BEADS_PER_NM3_TO_MM / BIN_VOL_NM3)

    counts_lab, _ = np.histogram(z_lab, bins=BIN_EDGES)
    rho_lab_mM = counts_lab * (BEADS_PER_NM3_TO_MM / BIN_VOL_NM3)

    core_mask = np.abs(BIN_CENTERS) <= CORE_HALF_NM
    dilute_mask = np.abs(BIN_CENTERS) >= DILUTE_MIN_NM

    c_core = float(rho_cen_mM[core_mask].mean())
    c_dilute = float(rho_cen_mM[dilute_mask].mean())
    c_core_lab = float(rho_lab_mM[core_mask].mean())
    c_dilute_lab = float(rho_lab_mM[dilute_mask].mean())
    c_peak = float(rho_cen_mM.max())
    c_min = float(rho_cen_mM.min())
    c_std_z = float(rho_cen_mM.std())
    c_std_z_lab = float(rho_lab_mM.std())

    rg_nm = mean_single_chain_rg_nm(pos_nm, box_nm) if compute_rg else np.nan

    rec = {
        "time_ns": time_ns,
        "z_center_nm": z_center,
        "core_mM": c_core,
        "dilute_mM": c_dilute,
        "core_mg_mL": c_core * res_mM_to_mg_mL,
        "dilute_mg_mL": c_dilute * res_mM_to_mg_mL,
        "core_over_dilute": (c_core / c_dilute) if c_dilute > 1e-6 else np.nan,
        "core_lab_mM": c_core_lab,
        "dilute_lab_mM": c_dilute_lab,
        "peak_mM": c_peak,
        "min_mM": c_min,
        "profile_std_mM": c_std_z,
        "profile_std_lab_mM": c_std_z_lab,
        "R_order_beads": r_order_beads,
        "R_order_chains": r_order_chains,
        "chain_z_com_std_nm": z_com_std,
        "mean_chain_Rg_nm": rg_nm,
    }
    return rec, rho_cen_mM, rho_lab_mM


def main() -> int:
    t0 = time.perf_counter()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    chain_mass_kda = get_chain_mass_kda(TASK_DIR / "system.xml")
    mean_res_mass_da = (chain_mass_kda * 1000.0) / CHAIN_LEN
    # 1 mM of residues = 1e-3 mol/L * mean_res_mass_da g/mol = 1e-3 * mean_res_mass_da mg/mL
    res_mM_to_mg_mL = mean_res_mass_da * 1.0e-3
    box_mean_mM = (N_BEADS / (LX_NM * LY_NM * LZ_NM)) * BEADS_PER_NM3_TO_MM
    box_mean_mg_mL = box_mean_mM * res_mM_to_mg_mL

    print(
        f"MED1 chain mass = {chain_mass_kda:.3f} kDa (mean residue = {mean_res_mass_da:.2f} Da) | "
        f"Box mean = {box_mean_mM:.2f} mM ({box_mean_mg_mL:.2f} mg/mL)",
        flush=True,
    )

    box_nm = np.array([LX_NM, LY_NM, LZ_NM], dtype=np.float64)
    records: list[dict[str, float]] = []
    kymo_cen: list[np.ndarray] = []
    kymo_lab: list[np.ndarray] = []

    # Frame 0: start.pdb (t = 0 ns)
    u0 = mda.Universe(str(TASK_DIR / "start.pdb"))
    assert u0.atoms.n_atoms == N_BEADS
    pos0 = u0.atoms.positions.astype(np.float64) / 10.0
    rec0, rcen0, rlab0 = analyze_frame(pos0, 0.0, box_nm, res_mM_to_mg_mL, compute_rg=True)
    records.append(rec0)
    kymo_cen.append(rcen0)
    kymo_lab.append(rlab0)

    # Trajectory frames: stride 5 ns across 1..5000 ns
    u = mda.Universe(str(TASK_DIR / "start.pdb"), str(TASK_DIR / "output.dcd"))
    n_traj = len(u.trajectory)
    print(f"Loaded output.dcd with {n_traj} frames; sampling every {STRIDE_FRAMES} frames.", flush=True)

    sample_indices = list(range(0, n_traj, STRIDE_FRAMES))
    if sample_indices[-1] != n_traj - 1:
        sample_indices.append(n_traj - 1)

    for idx_pos, frame_idx in enumerate(sample_indices):
        u.trajectory[frame_idx]
        time_ns = float(frame_idx + 1)  # 1 ns per saved DCD frame
        pos = u.atoms.positions.astype(np.float64) / 10.0
        # Compute Rg every 50 ns (100 samples across 5 us) to keep runtime super fast
        do_rg = (frame_idx % 50 == 0) or (frame_idx == n_traj - 1)
        rec, rcen, rlab = analyze_frame(pos, time_ns, box_nm, res_mM_to_mg_mL, compute_rg=do_rg)
        records.append(rec)
        kymo_cen.append(rcen)
        kymo_lab.append(rlab)

    trace_df = pd.DataFrame(records)
    kymo_cen_arr = np.vstack(kymo_cen)  # (n_times, N_BINS)
    kymo_lab_arr = np.vstack(kymo_lab)

    trace_df.to_csv(TABLES_DIR / "slab_time_trace.csv", index=False)
    np.savez_compressed(
        TABLES_DIR / "slab_kymograph.npz",
        time_ns=trace_df["time_ns"].to_numpy(dtype=np.float64),
        z_centers_nm=BIN_CENTERS,
        z_edges_nm=BIN_EDGES,
        rho_centered_mM=kymo_cen_arr,
        rho_lab_mM=kymo_lab_arr,
        res_mM_to_mg_mL=res_mM_to_mg_mL,
        box_mean_mM=box_mean_mM,
    )

    # Time-window averaged z-density profiles
    windows = [
        ("0.00-0.05 us (init)", 0.0, 50.0),
        ("0.5-1.0 us", 500.0, 1000.0),
        ("1.0-2.0 us", 1000.0, 2000.0),
        ("2.0-3.0 us", 2000.0, 3000.0),
        ("3.0-4.0 us", 3000.0, 4000.0),
        ("4.0-5.0 us", 4000.0, 5000.0),
    ]
    t_arr = trace_df["time_ns"].to_numpy(dtype=np.float64)
    prof_rows: list[dict[str, object]] = []
    win_summary_rows: list[dict[str, object]] = []

    core_mask = np.abs(BIN_CENTERS) <= CORE_HALF_NM
    dilute_mask = np.abs(BIN_CENTERS) >= DILUTE_MIN_NM

    for label, t_lo, t_hi in windows:
        mask = (t_arr >= t_lo) & (t_arr <= t_hi)
        sub_cen = kymo_cen_arr[mask]
        sub_lab = kymo_lab_arr[mask]
        sub_tr = trace_df.loc[mask]

        mean_cen = sub_cen.mean(axis=0)
        sd_cen = sub_cen.std(axis=0, ddof=1)
        mean_lab = sub_lab.mean(axis=0)
        sd_lab = sub_lab.std(axis=0, ddof=1)

        for zi, zval in enumerate(BIN_CENTERS):
            prof_rows.append({
                "window": label,
                "z_nm": float(zval),
                "rho_cen_mM_mean": float(mean_cen[zi]),
                "rho_cen_mM_sd": float(sd_cen[zi]),
                "rho_lab_mM_mean": float(mean_lab[zi]),
                "rho_lab_mM_sd": float(sd_lab[zi]),
                "rho_cen_mg_mL_mean": float(mean_cen[zi] * res_mM_to_mg_mL),
            })

        c_core = float(mean_cen[core_mask].mean())
        c_dil = float(mean_cen[dilute_mask].mean())
        c_core_lab = float(mean_lab[core_mask].mean())
        c_dil_lab = float(mean_lab[dilute_mask].mean())
        rg_vals = sub_tr["mean_chain_Rg_nm"].dropna()
        win_summary_rows.append({
            "window": label,
            "n_frames": int(mask.sum()),
            "core_cen_mM": c_core,
            "dilute_cen_mM": c_dil,
            "core_over_dilute_cen": (c_core / c_dil) if c_dil > 1e-6 else np.nan,
            "core_lab_mM": c_core_lab,
            "dilute_lab_mM": c_dil_lab,
            "core_over_dilute_lab": (c_core_lab / c_dil_lab) if c_dil_lab > 1e-6 else np.nan,
            "peak_cen_mM": float(mean_cen.max()),
            "min_cen_mM": float(mean_cen.min()),
            "profile_std_cen_mM": float(mean_cen.std()),
            "profile_std_lab_mM": float(mean_lab.std()),
            "R_order_beads_mean": float(sub_tr["R_order_beads"].mean()),
            "R_order_chains_mean": float(sub_tr["R_order_chains"].mean()),
            "chain_z_com_std_nm": float(sub_tr["chain_z_com_std_nm"].mean()),
            "mean_chain_Rg_nm": float(rg_vals.mean()) if len(rg_vals) else np.nan,
        })

    prof_df = pd.DataFrame(prof_rows)
    win_df = pd.DataFrame(win_summary_rows)
    prof_df.to_csv(TABLES_DIR / "slab_z_profiles_windows.csv", index=False)
    win_df.to_csv(TABLES_DIR / "slab_window_summary.csv", index=False)

    # Ideal uniform random 50-chain expectation (both uncentered and circular-mean centered)
    uniform_z_std = LZ_NM / np.sqrt(12.0)  # 86.6025 nm
    rng_u = np.random.default_rng(2026)
    u_z = rng_u.uniform(0.0, LZ_NM, size=(5000, N_CHAINS))
    u_th = (2.0 * np.pi / LZ_NM) * u_z
    u_c = np.cos(u_th).mean(axis=1)
    u_s = np.sin(u_th).mean(axis=1)
    u_r = np.hypot(u_c, u_s)
    u_zc = np.mod(np.arctan2(u_s, u_c) * (LZ_NM / (2.0 * np.pi)), LZ_NM)
    u_shifted = np.mod(u_z - u_zc[:, None] + 0.5 * LZ_NM, LZ_NM) - 0.5 * LZ_NM
    uniform_z_std_cen = float(u_shifted.std(axis=1).mean())
    uniform_r_order_50 = float(u_r.mean())
    # Expected centered core/dilute ratio for 50 uniform point-chains
    u_core_frac = float((np.abs(u_shifted) <= CORE_HALF_NM).mean()) / (2.0 * CORE_HALF_NM / LZ_NM)
    u_dil_frac = float((np.abs(u_shifted) >= DILUTE_MIN_NM).mean()) / (2.0 * (0.5 * LZ_NM - DILUTE_MIN_NM) / LZ_NM)

    meta = {
        "task_id": "work/M50O0_slab",
        "n_chains": N_CHAINS,
        "chain_length_aa": CHAIN_LEN,
        "chain_mass_kda": round(chain_mass_kda, 4),
        "mean_residue_mass_da": round(mean_res_mass_da, 4),
        "box_nm": [LX_NM, LY_NM, LZ_NM],
        "box_mean_mM": round(box_mean_mM, 4),
        "box_mean_mg_mL": round(box_mean_mg_mL, 4),
        "n_dcd_frames": n_traj,
        "sampled_frames": len(records),
        "uniform_z_com_std_nm": round(uniform_z_std, 4),
        "uniform_z_com_std_centered_nm": round(uniform_z_std_cen, 4),
        "uniform_R_order_50chains": round(uniform_r_order_50, 4),
        "uniform_centered_core_mM": round(box_mean_mM * u_core_frac, 2),
        "uniform_centered_dilute_mM": round(box_mean_mM * u_dil_frac, 2),
        "t0_core_mM": round(float(rec0["core_mM"]), 2),
        "t0_dilute_mM": round(float(rec0["dilute_mM"]), 2),
        "t0_Rg_nm": round(float(rec0["mean_chain_Rg_nm"]), 2),
    }
    (TABLES_DIR / "slab_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("\n=== Window Summary ===")
    print(win_df.to_string(index=False))
    print(
        f"\nUniform ideal 50-chain expectation: box_mean={box_mean_mM:.2f} mM | "
        f"z_COM_std={uniform_z_std:.2f} nm (centered={uniform_z_std_cen:.2f} nm) | "
        f"R_order(50 chains)={uniform_r_order_50:.3f} | "
        f"centered core/dilute={box_mean_mM*u_core_frac:.1f}/{box_mean_mM*u_dil_frac:.1f} mM "
        f"(ratio={u_core_frac/u_dil_frac:.2f})"
    )
    print(f"Finished basic slab analysis in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

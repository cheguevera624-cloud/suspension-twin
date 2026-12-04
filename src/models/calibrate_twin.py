"""Least-squares calibration of nominal quarter-car twin parameters on training scenarios."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.comfort.iso2631 import weighted_rms
from src.simulator.quarter_car import QuarterCarParams, simulate_quarter_car


def calibrate_nominal_twin_params(
    train_scenario_ids: set[str],
    comfort_df: pd.DataFrame,
    fused_dir: Path | str,
    scenarios_cfg: dict[str, Any],
    wk_cfg: dict[str, Any],
    n_calib_scenarios: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    """Calibrate nominal (m_s, k_s, c_s) by least squares on training scenarios only."""
    rng = np.random.default_rng(seed)
    train_sub = comfort_df[comfort_df["scenario_id"].isin(train_scenario_ids)].copy()
    if len(train_sub) > n_calib_scenarios:
        chosen_idx = rng.choice(len(train_sub), size=n_calib_scenarios, replace=False)
        train_sub = train_sub.iloc[chosen_idx]

    fused_path = Path(fused_dir)
    veh = scenarios_cfg["vehicle"]
    solver_cfg = scenarios_cfg["simulation"]["solver"]
    m_u = float(veh["unsprung_mass_kg"])
    k_t = float(veh["tire_stiffness_n_m"])
    c_t = float(veh["tire_damping_n_s_m"])

    # Preload fused road and target aw_true for fast least-squares iterations
    cached_inputs = []
    for row in train_sub.itertuples(index=False):
        f_df = pd.read_parquet(fused_path / f"{row.scenario_id}.parquet")
        t_eval = f_df["time_s"].to_numpy()
        z_r = f_df["z_r"].to_numpy()
        z_r_dot = np.gradient(z_r, t_eval)
        fs = 1.0 / float(t_eval[1] - t_eval[0])
        cached_inputs.append((t_eval, z_r, z_r_dot, fs, float(row.aw_true)))

    x0 = np.array(
        [
            float(veh["sprung_mass_kg"]["nominal"]),
            float(veh["suspension_stiffness_n_m"]),
            float(veh["damping_settings"]["medium"]),
        ],
        dtype=float,
    )
    bounds_lo = np.array([200.0, 15000.0, 700.0], dtype=float)
    bounds_hi = np.array([460.0, 32000.0, 3500.0], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        params = QuarterCarParams(
            sprung_mass_kg=float(x[0]),
            unsprung_mass_kg=m_u,
            suspension_stiffness_n_m=float(x[1]),
            suspension_damping_n_s_m=float(x[2]),
            tire_stiffness_n_m=k_t,
            tire_damping_n_s_m=c_t,
        )
        errs = []
        for t_eval, z_r, z_r_dot, fs, aw_true in cached_inputs:
            sim_df = simulate_quarter_car(t_eval, z_r, z_r_dot, params, solver_cfg)
            aw_sim = weighted_rms(sim_df["body_acc_m_s2"].to_numpy(), fs, wk_cfg)
            errs.append(aw_sim - aw_true)
        return np.asarray(errs, dtype=float)

    res = least_squares(residuals, x0=x0, bounds=(bounds_lo, bounds_hi), max_nfev=15)
    return {
        "sprung_mass_kg": float(res.x[0]),
        "suspension_stiffness_n_m": float(res.x[1]),
        "suspension_damping_n_s_m": float(res.x[2]),
    }

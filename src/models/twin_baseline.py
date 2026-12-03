"""Nominal quarter-car digital twin baseline driven by fused road estimates."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.comfort.iso2631 import load_comfort_config, weighted_rms
from src.models.dataset import load_models_config
from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car


def simulate_twin_from_fused_road(
    fused_df: pd.DataFrame,
    scenarios_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Drive nominal 2-DOF quarter-car simulator with fused road estimate ``z_r``."""
    t_eval = fused_df["time_s"].to_numpy()
    z_r = fused_df["z_r"].to_numpy()
    z_r_dot = np.gradient(z_r, t_eval)

    params = build_quarter_car_params(
        vehicle_cfg=scenarios_cfg["vehicle"],
        sprung_mass_kg=None,
        damping_setting="medium",
    )
    return simulate_quarter_car(
        t_eval=t_eval,
        z_r=z_r,
        z_r_dot=z_r_dot,
        params=params,
        solver_cfg=scenarios_cfg["simulation"]["solver"],
    )


def add_twin_baseline(
    dataset_df: pd.DataFrame | None = None,
    config_path: Path | str = "configs/models.yaml",
) -> pd.DataFrame:
    """Compute ``aw_twin`` and ``residual_target`` per window and save dataset."""
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    with Path(paths["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)
    comfort_cfg = load_comfort_config(paths["comfort_config"])
    wk_cfg = comfort_cfg["wk_filter"]
    min_valid = int(comfort_cfg["metrics"]["min_valid_samples"])

    df = pd.read_parquet(paths["dataset_path"]) if dataset_df is None else dataset_df.copy()
    fused_dir = Path(paths["fused_dir"])

    twin_cache: dict[str, pd.DataFrame] = {}
    aw_twin_vals = np.zeros(len(df), dtype=float)

    for idx, row in enumerate(df.itertuples(index=False)):
        sid = str(row.scenario_id)
        if sid not in twin_cache:
            fused_df = pd.read_parquet(fused_dir / f"{sid}.parquet")
            twin_cache[sid] = simulate_twin_from_fused_road(fused_df, scenarios_cfg)

        twin_df = twin_cache[sid]
        win = twin_df[(twin_df["time_s"] >= float(row.t_start_s)) & (twin_df["time_s"] < float(row.t_end_s))]
        t_win = win["time_s"].to_numpy()
        fs_twin = 1.0 / float(t_win[1] - t_win[0])
        aw_twin_vals[idx] = weighted_rms(
            win["body_acc_m_s2"].to_numpy(), fs_twin, wk_cfg, min_valid_samples=min_valid
        )

    df["aw_twin"] = aw_twin_vals
    df["residual_target"] = df["aw_true"] - df["aw_twin"]
    df.to_parquet(paths["dataset_path"], index=False)
    return df


if __name__ == "__main__":
    add_twin_baseline()

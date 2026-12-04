"""Sobol scenario generation and batch quarter-car simulation runner."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import qmc

from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car
from src.simulator.road import generate_iso8608_profile


def load_config(config_path: Path | str) -> dict[str, Any]:
    """Load YAML configuration from disk.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_scenario_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """Generate simulation scenario parameters using Sobol quasi-random sampling.

    Parameters
    ----------
    cfg:
        Full configuration dictionary loaded from YAML.

    Returns
    -------
    pd.DataFrame
        Scenario metadata table with columns ``scenario_id``, ``road_class``,
        ``speed_kmh``, ``sprung_mass_kg``, ``damping_setting``, and ``seed``.
    """
    base_seed = int(cfg["seed"])
    scen_cfg = cfg["scenarios"]
    veh_cfg = cfg["vehicle"]

    num_scenarios = int(scen_cfg["num_scenarios"])
    road_classes: list[str] = list(scen_cfg["road_classes"])
    damping_options: list[str] = list(scen_cfg["damping_options"])

    sampler = qmc.Sobol(d=4, scramble=True, seed=base_seed)
    u = sampler.random(n=num_scenarios)

    road_idx = np.clip((u[:, 0] * len(road_classes)).astype(int), 0, len(road_classes) - 1)
    speed_min = float(scen_cfg["speed_kmh"]["min"])
    speed_max = float(scen_cfg["speed_kmh"]["max"])
    speeds = speed_min + u[:, 1] * (speed_max - speed_min)

    mass_min = float(veh_cfg["sprung_mass_kg"]["min"])
    mass_max = float(veh_cfg["sprung_mass_kg"]["max"])
    masses = mass_min + u[:, 2] * (mass_max - mass_min)

    damp_idx = np.clip((u[:, 3] * len(damping_options)).astype(int), 0, len(damping_options) - 1)

    rows = [
        {
            "scenario_id": f"scenario_{i:04d}",
            "road_class": road_classes[int(road_idx[i])],
            "speed_kmh": float(speeds[i]),
            "sprung_mass_kg": float(masses[i]),
            "damping_setting": damping_options[int(damp_idx[i])],
            "seed": base_seed + i,
        }
        for i in range(num_scenarios)
    ]
    return pd.DataFrame(rows)


def _run_single_scenario(
    args: tuple[str, str, float, float, str, int, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any], Path]
) -> str:
    sid, road_class, speed_kmh, sprung_mass_kg, damping_setting, seed, t_eval, road_cfg, veh_cfg, solver_cfg, out_path = args
    z_r, z_r_dot = generate_iso8608_profile(
        t=t_eval,
        road_class=road_class,
        speed_kmh=speed_kmh,
        road_cfg=road_cfg,
        seed=seed,
    )
    params = build_quarter_car_params(
        vehicle_cfg=veh_cfg,
        sprung_mass_kg=sprung_mass_kg,
        damping_setting=damping_setting,
    )
    df = simulate_quarter_car(
        t_eval=t_eval,
        z_r=z_r,
        z_r_dot=z_r_dot,
        params=params,
        solver_cfg=solver_cfg,
    )
    file_path = out_path / f"{sid}.parquet"
    df.to_parquet(file_path, index=False)
    return str(file_path).replace("\\", "/")


def run_scenarios(
    config_path: Path | str = "configs/scenarios.yaml",
    output_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Run all Sobol-sampled scenarios and save parquet outputs and metadata CSV.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.
    output_dir:
        Optional directory override for saving parquet files and metadata CSV.

    Returns
    -------
    pd.DataFrame
        Metadata DataFrame including file paths for all generated scenarios.
    """
    cfg = load_config(config_path)
    sim_cfg = cfg["simulation"]
    road_cfg = cfg["road"]
    veh_cfg = cfg["vehicle"]
    scen_cfg = cfg["scenarios"]

    out_path = Path(scen_cfg["output_dir"] if output_dir is None else output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sample_rate_hz = int(sim_cfg["sample_rate_hz"])
    duration_s = float(sim_cfg["duration_s"])
    t_eval = np.arange(0.0, duration_s, 1.0 / sample_rate_hz)

    scenarios_df = generate_scenario_table(cfg)
    tasks = [
        (
            str(row.scenario_id),
            str(row.road_class),
            float(row.speed_kmh),
            float(row.sprung_mass_kg),
            str(row.damping_setting),
            int(row.seed),
            t_eval,
            road_cfg,
            veh_cfg,
            sim_cfg["solver"],
            out_path,
        )
        for row in scenarios_df.itertuples(index=False)
    ]

    if len(tasks) <= 8:
        parquet_files = [_run_single_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            parquet_files = list(pool.map(_run_single_scenario, tasks, chunksize=8))

    metadata_df = scenarios_df.copy()
    metadata_df["parquet_path"] = parquet_files
    metadata_path = out_path / str(scen_cfg["metadata_filename"])
    metadata_df.to_csv(metadata_path, index=False)
    return metadata_df


if __name__ == "__main__":
    run_scenarios()

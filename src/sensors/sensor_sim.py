"""Simulated sensor models with noise, delay, drift, dropouts, and anomalies."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_sensor_config(config_path: Path | str) -> dict[str, Any]:
    """Load sensor and pipeline YAML configuration.

    Parameters
    ----------
    config_path:
        Path to ``configs/sensors.yaml``.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resample_with_delay(
    t_raw: np.ndarray,
    y_raw: np.ndarray,
    sample_rate_hz: int,
    delay_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a raw signal onto a sensor grid with a positive time delay."""
    duration_s = float(t_raw[-1] + (t_raw[1] - t_raw[0]))
    t_sensor = np.arange(0.0, duration_s, 1.0 / float(sample_rate_hz))
    delay_s = float(delay_ms) / 1000.0
    y_delayed = np.interp(t_sensor - delay_s, t_raw, y_raw)
    return t_sensor, y_delayed


def _inject_faults(
    values: np.ndarray,
    sensor_cfg: dict[str, Any],
    rng: np.random.Generator,
    sat_min: float,
    sat_max: float,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject spikes, flatlines, saturation, and short/long dropouts with labels."""
    n = len(values)
    out = values.astype(float).copy()
    labels = np.full(n, "none", dtype=object)

    anom = sensor_cfg["anomalies"]
    drop = sensor_cfg["dropout"]
    scale = max(float(np.std(values)), float(noise_std), 1e-6)

    # 1. Spikes
    spike_mask = rng.random(n) < float(anom["spike_prob"])
    spike_signs = rng.choice([-1.0, 1.0], size=n)
    spike_amp = float(anom["spike_sigma"]) * scale
    out[spike_mask] += spike_signs[spike_mask] * spike_amp
    labels[spike_mask] = "spike"

    # 2. Flatlines
    i = 0
    while i < n:
        if rng.random() < float(anom["flatline_prob"]):
            length = int(
                rng.integers(int(anom["flatline_min_samples"]), int(anom["flatline_max_samples"]) + 1)
            )
            end = min(i + length, n)
            out[i:end] = out[i]
            labels[i:end] = "flatline"
            i = end
        else:
            i += 1

    # 3. Saturation
    i = 0
    while i < n:
        if rng.random() < float(anom["saturation_prob"]):
            length = int(
                rng.integers(
                    int(anom["saturation_min_samples"]), int(anom["saturation_max_samples"]) + 1
                )
            )
            end = min(i + length, n)
            sat_val = sat_max if rng.random() < 0.5 else sat_min
            out[i:end] = sat_val
            labels[i:end] = "saturation"
            i = end
        else:
            i += 1

    # 4. Short dropouts
    i = 0
    while i < n:
        if rng.random() < float(drop["short_prob"]):
            length = int(
                rng.integers(int(drop["short_min_samples"]), int(drop["short_max_samples"]) + 1)
            )
            end = min(i + length, n)
            out[i:end] = np.nan
            labels[i:end] = "dropout_short"
            i = end
        else:
            i += 1

    # 5. Long dropouts
    i = 0
    while i < n:
        if rng.random() < float(drop["long_prob"]):
            length = int(
                rng.integers(int(drop["long_min_samples"]), int(drop["long_max_samples"]) + 1)
            )
            end = min(i + length, n)
            out[i:end] = np.nan
            labels[i:end] = "dropout_long"
            i = end
        else:
            i += 1

    return out, labels


def _add_noise_bias_drift(
    t: np.ndarray,
    y: np.ndarray,
    noise_std: float,
    bias: float,
    drift_rate_per_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Gaussian noise, constant bias, and linear drift to a clean signal."""
    noise = rng.normal(0.0, float(noise_std), size=len(t))
    drift = float(drift_rate_per_s) * t
    return y + float(bias) + drift + noise


def simulate_scenario_sensors(
    raw_df: pd.DataFrame,
    speed_kmh: float,
    sensors_cfg: dict[str, Any],
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Generate measured sensor DataFrames for a single simulated scenario.

    Parameters
    ----------
    raw_df:
        Clean 1000 Hz scenario DataFrame from ``data/raw/``.
    speed_kmh:
        Scenario forward vehicle speed [km/h].
    sensors_cfg:
        ``sensors`` section from ``configs/sensors.yaml``.
    seed:
        Random seed for reproducible noise and fault generation.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from sensor name to measured DataFrame with ``time_s``,
        sensor signal column(s), and ``fault_label``.
    """
    rng = np.random.default_rng(seed)
    t_raw = raw_df["time_s"].to_numpy()
    speed_ms = float(speed_kmh) / 3.6
    speed_series = np.full_like(t_raw, speed_ms, dtype=float)

    results: dict[str, pd.DataFrame] = {}

    for sensor_name, s_cfg in sensors_cfg.items():
        fs = int(s_cfg["sample_rate_hz"])
        delay_ms = float(s_cfg["delay_ms"])

        if sensor_name == "imu":
            t_s, acc_clean = _resample_with_delay(
                t_raw, raw_df["body_acc_m_s2"].to_numpy(), fs, delay_ms
            )
            travel_vel = np.gradient(raw_df["suspension_travel_m"].to_numpy(), t_raw)
            gyro_raw = travel_vel * float(s_cfg["gyro_gain_from_travel"])
            _, gyro_clean = _resample_with_delay(t_raw, gyro_raw, fs, delay_ms)

            acc_noisy = _add_noise_bias_drift(
                t_s,
                acc_clean,
                float(s_cfg["noise_std"]),
                float(s_cfg["bias"]),
                float(s_cfg["drift_rate_per_s"]),
                rng,
            )
            gyro_noisy = _add_noise_bias_drift(
                t_s,
                gyro_clean,
                float(s_cfg["gyro_noise_std"]),
                float(s_cfg["gyro_bias"]),
                float(s_cfg["drift_rate_per_s"]),
                rng,
            )
            acc_faulty, labels = _inject_faults(
                acc_noisy,
                s_cfg,
                rng,
                float(s_cfg["saturation_min"]),
                float(s_cfg["saturation_max"]),
                float(s_cfg["noise_std"]),
            )
            # Propagate NaN dropouts to gyro channel as well
            gyro_faulty = gyro_noisy.copy()
            gyro_faulty[np.isnan(acc_faulty)] = np.nan

            results[sensor_name] = pd.DataFrame(
                {
                    "time_s": t_s,
                    "imu_accel_z": acc_faulty,
                    "imu_gyro_y": gyro_faulty,
                    "fault_label": labels,
                }
            )
        else:
            src_col = str(s_cfg["source_column"])
            y_raw = speed_series if src_col == "speed_ms" else raw_df[src_col].to_numpy()
            t_s, y_clean = _resample_with_delay(t_raw, y_raw, fs, delay_ms)
            y_noisy = _add_noise_bias_drift(
                t_s,
                y_clean,
                float(s_cfg["noise_std"]),
                float(s_cfg["bias"]),
                float(s_cfg["drift_rate_per_s"]),
                rng,
            )
            y_faulty, labels = _inject_faults(
                y_noisy,
                s_cfg,
                rng,
                float(s_cfg["saturation_min"]),
                float(s_cfg["saturation_max"]),
                float(s_cfg["noise_std"]),
            )
            results[sensor_name] = pd.DataFrame(
                {
                    "time_s": t_s,
                    sensor_name: y_faulty,
                    "fault_label": labels,
                }
            )

    return results


def _sim_one_sensor_scenario(
    args: tuple[str, str, float, dict[str, Any], int, Path]
) -> list[dict[str, Any]]:
    sid, raw_path, speed_kmh, sensors_cfg, seed, measured_dir = args
    raw_df = pd.read_parquet(raw_path)
    sensor_dfs = simulate_scenario_sensors(
        raw_df=raw_df,
        speed_kmh=speed_kmh,
        sensors_cfg=sensors_cfg,
        seed=seed,
    )
    rows: list[dict[str, Any]] = []
    for sensor_name, s_df in sensor_dfs.items():
        out_file = measured_dir / f"{sid}_{sensor_name}.parquet"
        s_df.to_parquet(out_file, index=False)
        counts = s_df["fault_label"].value_counts().to_dict()
        rows.append(
            {
                "scenario_id": sid,
                "sensor": sensor_name,
                "n_samples": len(s_df),
                "n_spike": int(counts.get("spike", 0)),
                "n_flatline": int(counts.get("flatline", 0)),
                "n_saturation": int(counts.get("saturation", 0)),
                "n_dropout_short": int(counts.get("dropout_short", 0)),
                "n_dropout_long": int(counts.get("dropout_long", 0)),
                "parquet_path": str(out_file).replace("\\", "/"),
            }
        )
    return rows


def run_sensor_simulation(config_path: Path | str = "configs/sensors.yaml") -> pd.DataFrame:
    """Simulate all sensors for every scenario in raw metadata and save to disk.

    Parameters
    ----------
    config_path:
        Path to ``configs/sensors.yaml``.

    Returns
    -------
    pd.DataFrame
        Faults metadata summary DataFrame saved to ``faults_metadata.csv``.
    """
    cfg = load_sensor_config(config_path)
    paths = cfg["paths"]
    base_seed = int(cfg["seed"])
    sensors_cfg = cfg["sensors"]

    raw_meta = pd.read_csv(paths["raw_metadata"])
    measured_dir = Path(paths["measured_dir"])
    measured_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(row.scenario_id),
            str(row.parquet_path),
            float(row.speed_kmh),
            sensors_cfg,
            base_seed + idx,
            measured_dir,
        )
        for idx, row in enumerate(raw_meta.itertuples(index=False))
    ]
    if len(tasks) <= 8:
        nested = [_sim_one_sensor_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            nested = list(pool.map(_sim_one_sensor_scenario, tasks, chunksize=8))

    fault_rows = [r for sub in nested for r in sub]
    faults_df = pd.DataFrame(fault_rows)
    faults_df.to_csv(paths["faults_metadata"], index=False)
    return faults_df


if __name__ == "__main__":
    run_sensor_simulation()

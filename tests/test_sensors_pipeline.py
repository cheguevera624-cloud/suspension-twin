"""Unit tests for Phase 2 sensor simulation and signal processing pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.clean import (
    clean_synchronized_dataframe,
    detect_spikes_hampel,
    handle_dropouts,
    process_scenario,
)
from src.pipeline.sync import estimate_delay_ms
from src.sensors.sensor_sim import load_sensor_config, simulate_scenario_sensors

SENSORS_CFG_PATH = Path("configs/sensors.yaml")


def _make_synthetic_raw_df(duration_s: float = 5.0, fs: int = 1000) -> pd.DataFrame:
    """Create a multi-frequency synthetic raw scenario DataFrame for fast testing."""
    t = np.arange(0.0, duration_s, 1.0 / fs)
    body_acc = 1.5 * np.sin(2.0 * np.pi * 1.4 * t) + 0.6 * np.cos(2.0 * np.pi * 4.2 * t)
    wheel_acc = 12.0 * np.sin(2.0 * np.pi * 11.0 * t) + 3.0 * np.sin(2.0 * np.pi * 2.5 * t)
    susp_travel = 0.02 * np.sin(2.0 * np.pi * 1.4 * t - 0.4)
    return pd.DataFrame(
        {
            "time_s": t,
            "road_elevation_m": 0.01 * np.sin(2.0 * np.pi * 1.2 * t),
            "body_acc_m_s2": body_acc,
            "wheel_acc_m_s2": wheel_acc,
            "suspension_travel_m": susp_travel,
        }
    )


def test_delay_20ms_recovered_within_2ms() -> None:
    """Verify cross-correlation sync recovers an injected 20 ms delay within 2 ms."""
    cfg = load_sensor_config(SENSORS_CFG_PATH)
    sync_cfg = cfg["pipeline"]["sync"]

    t_ref = np.arange(0.0, 5.0, 1.0 / 1000.0)
    y_ref = (
        1.5 * np.sin(2.0 * np.pi * 1.5 * t_ref)
        + 0.8 * np.cos(2.0 * np.pi * 6.0 * t_ref)
        + 0.4 * np.sin(2.0 * np.pi * 13.0 * t_ref)
    )

    rng = np.random.default_rng(int(cfg["seed"]))
    t_sig = np.arange(0.0, 5.0, 1.0 / 200.0)
    delay_ms = 20.0
    y_sig = np.interp(t_sig - delay_ms / 1000.0, t_ref, y_ref) + rng.normal(0.0, 0.05, len(t_sig))

    est_delay = estimate_delay_ms(
        t_sig=t_sig,
        y_sig=y_sig,
        t_ref=t_ref,
        y_ref=y_ref,
        max_delay_ms=float(sync_cfg["max_delay_ms"]),
        corr_rate_hz=int(sync_cfg["corr_rate_hz"]),
        min_signal_std=float(sync_cfg["min_signal_std_for_corr"]),
    )
    assert est_delay is not None
    assert abs(est_delay - delay_ms) <= 2.0


def test_injected_spikes_detected_above_90_percent_recall() -> None:
    """Verify Hampel spike detector achieves > 90% recall on injected spikes."""
    cfg = load_sensor_config(SENSORS_CFG_PATH)
    anom_cfg = cfg["pipeline"]["anomaly_detection"]
    rng = np.random.default_rng(int(cfg["seed"]))

    t = np.arange(0.0, 10.0, 1.0 / 200.0)
    clean = 1.5 * np.sin(2.0 * np.pi * 1.5 * t) + rng.normal(0.0, 0.05, len(t))

    spike_indices = np.arange(20, len(t) - 20, 40)
    corrupted = clean.copy()
    corrupted[spike_indices] += rng.choice([-1.0, 1.0], size=len(spike_indices)) * 12.0

    _, spike_flag = detect_spikes_hampel(
        corrupted,
        window_samples=int(anom_cfg["hampel_window_samples"]),
        n_sigma=float(anom_cfg["hampel_n_sigma"]),
    )
    recall = float(spike_flag[spike_indices].mean())
    assert recall > 0.90


def test_short_gaps_interpolated_and_long_gaps_masked() -> None:
    """Verify short NaN gaps are interpolated and long NaN gaps stay masked."""
    cfg = load_sensor_config(SENSORS_CFG_PATH)
    fs = int(cfg["pipeline"]["common_rate_hz"])
    short_max_ms = float(cfg["pipeline"]["dropout"]["short_gap_max_ms"])

    y = np.sin(np.linspace(0.0, 4.0 * np.pi, 400))
    # Short gap: 5 samples = 25 ms (<= 100 ms)
    y[50:55] = np.nan
    # Long gap: 40 samples = 200 ms (> 100 ms)
    y[200:240] = np.nan

    out, mask = handle_dropouts(y, sample_rate_hz=fs, short_gap_max_ms=short_max_ms)

    assert mask[50:55].all()
    assert not np.isnan(out[50:55]).any()

    assert not mask[200:240].any()
    assert np.isnan(out[200:240]).all()


def test_end_to_end_pipeline_no_unexpected_nans_and_columns() -> None:
    """Verify full sensor simulation + pipeline produces expected columns and no unmasked NaNs."""
    cfg = load_sensor_config(SENSORS_CFG_PATH)
    raw_df = _make_synthetic_raw_df(duration_s=5.0, fs=1000)

    sensor_dfs = simulate_scenario_sensors(
        raw_df=raw_df,
        speed_kmh=60.0,
        sensors_cfg=cfg["sensors"],
        seed=int(cfg["seed"]),
    )
    assert set(sensor_dfs.keys()) == set(cfg["sensors"].keys())

    processed_df, delays = process_scenario(
        sensor_dfs=sensor_dfs,
        cfg=cfg,
        duration_s=5.0,
        seed=int(cfg["seed"]),
        reference_df=raw_df,
    )

    assert len(delays) == len(cfg["sensors"])
    signal_cols = [
        "body_acc",
        "wheel_acc",
        "suspension_travel",
        "wheel_speed",
        "vehicle_speed",
        "imu_accel_z",
        "imu_gyro_y",
    ]
    for col in signal_cols:
        assert col in processed_df.columns
        assert f"mask_{col}" in processed_df.columns
        assert f"anomaly_flag_{col}" in processed_df.columns

        valid_mask = processed_df[f"mask_{col}"].to_numpy(dtype=bool)
        vals = processed_df[col].to_numpy()
        assert not np.isnan(vals[valid_mask]).any(), f"Unexpected NaN in unmasked region of {col}"
        assert np.isnan(vals[~valid_mask]).all(), f"Expected NaN in masked region of {col}"

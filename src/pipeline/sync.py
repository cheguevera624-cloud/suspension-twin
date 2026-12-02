"""Signal synchronization and cross-correlation delay estimation."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


def _prepare_for_correlation(
    t: np.ndarray,
    y: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Interpolate NaNs, clip extreme spikes, and resample onto a uniform grid."""
    valid = np.isfinite(y)
    if valid.sum() < 2:
        return np.zeros_like(t_grid)

    y_clean = np.interp(t, t[valid], y[valid])
    med = float(np.median(y_clean))
    mad = float(np.median(np.abs(y_clean - med)))
    scale = max(1.4826 * mad, 1e-6)
    y_clipped = np.clip(y_clean, med - 5.0 * scale, med + 5.0 * scale)
    y_grid = np.interp(t_grid, t, y_clipped)
    return y_grid - float(np.mean(y_grid))


def estimate_delay_ms(
    t_sig: np.ndarray,
    y_sig: np.ndarray,
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    max_delay_ms: float = 100.0,
    corr_rate_hz: int = 500,
    min_signal_std: float = 1e-3,
) -> float | None:
    """Estimate time delay (ms) of a signal relative to a reference via cross-correlation.

    A positive returned delay means ``y_sig`` lags behind ``y_ref`` (i.e. ``y_sig(t) ≈ y_ref(t - delay)``).
    Returns ``None`` if either signal has insufficient variance for correlation.
    """
    t_start = max(float(t_sig[0]), float(t_ref[0]))
    t_end = min(float(t_sig[-1]), float(t_ref[-1]))
    if t_end <= t_start:
        return None

    dt = 1.0 / float(corr_rate_hz)
    t_grid = np.arange(t_start, t_end, dt)
    if len(t_grid) < 10:
        return None

    sig_grid = _prepare_for_correlation(t_sig, y_sig, t_grid)
    ref_grid = _prepare_for_correlation(t_ref, y_ref, t_grid)

    if float(np.std(sig_grid)) < min_signal_std or float(np.std(ref_grid)) < min_signal_std:
        return None

    corr = signal.correlate(sig_grid, ref_grid, mode="full")
    lags = signal.correlation_lags(len(sig_grid), len(ref_grid), mode="full")
    max_lag_samples = int(round((float(max_delay_ms) / 1000.0) * corr_rate_hz))

    mask = np.abs(lags) <= max_lag_samples
    corr_win = corr[mask]
    lags_win = lags[mask]

    peak_idx = int(np.argmax(corr_win))
    lag_est = float(lags_win[peak_idx])

    # Parabolic sub-sample peak interpolation
    if 0 < peak_idx < len(corr_win) - 1:
        y0, y1, y2 = float(corr_win[peak_idx - 1]), float(corr_win[peak_idx]), float(corr_win[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            lag_est += float(np.clip(delta, -0.5, 0.5))

    return lag_est * (1000.0 / float(corr_rate_hz))


def align_and_resample_sensors(
    sensor_dfs: dict[str, pd.DataFrame],
    common_rate_hz: int,
    duration_s: float,
    sync_cfg: dict[str, Any],
    sensors_cfg: dict[str, Any],
    reference_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate sensor delays, align timestamps, and resample onto a common timeline.

    Parameters
    ----------
    sensor_dfs:
        Mapping of sensor name to measured DataFrame.
    common_rate_hz:
        Target synchronized sampling rate [Hz].
    duration_s:
        Total scenario duration [s].
    sync_cfg:
        ``pipeline.sync`` section from ``configs/sensors.yaml``.
    sensors_cfg:
        ``sensors`` section from ``configs/sensors.yaml``.
    reference_df:
        Optional reference DataFrame (e.g. raw or digital-twin signals) for delay estimation.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float]]
        Synchronized DataFrame on ``time_s`` at ``common_rate_hz``, and estimated
        delays [ms] per sensor.
    """
    t_common = np.arange(0.0, float(duration_s), 1.0 / float(common_rate_hz))
    base_df = pd.DataFrame({"time_s": t_common})
    estimated_delays: dict[str, float] = {}

    for sensor_name, s_df in sensor_dfs.items():
        s_cfg = sensors_cfg[sensor_name]
        t_sig = s_df["time_s"].to_numpy()

        # Choose signal column for delay estimation
        corr_col = "imu_accel_z" if sensor_name == "imu" else sensor_name
        y_sig = s_df[corr_col].to_numpy()

        delay_ms: float | None = None
        if reference_df is not None:
            ref_col = "body_acc_m_s2" if sensor_name == "imu" else str(s_cfg.get("source_column", ""))
            if ref_col in reference_df.columns:
                delay_ms = estimate_delay_ms(
                    t_sig=t_sig,
                    y_sig=y_sig,
                    t_ref=reference_df["time_s"].to_numpy(),
                    y_ref=reference_df[ref_col].to_numpy(),
                    max_delay_ms=float(sync_cfg["max_delay_ms"]),
                    corr_rate_hz=int(sync_cfg["corr_rate_hz"]),
                    min_signal_std=float(sync_cfg["min_signal_std_for_corr"]),
                )

        if delay_ms is None:
            delay_ms = float(s_cfg["delay_ms"])
        estimated_delays[sensor_name] = float(delay_ms)

        aligned_df = s_df.copy()
        aligned_df["time_s"] = aligned_df["time_s"] - (delay_ms / 1000.0)
        aligned_df = aligned_df.sort_values("time_s")

        value_cols = [c for c in s_df.columns if c not in ("time_s", "fault_label")]
        tol = 1.0 / float(s_cfg["sample_rate_hz"])
        merged = pd.merge_asof(
            base_df,
            aligned_df[["time_s", *value_cols]],
            on="time_s",
            direction="nearest",
            tolerance=tol,
        )
        for col in value_cols:
            base_df[col] = merged[col].to_numpy()

    return base_df, estimated_delays

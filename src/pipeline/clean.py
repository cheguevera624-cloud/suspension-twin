"""Dropout handling, anomaly detection, and Butterworth filtering pipeline."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.ensemble import IsolationForest

from src.pipeline.sync import align_and_resample_sensors
from src.sensors.sensor_sim import load_sensor_config


def handle_dropouts(
    values: np.ndarray,
    sample_rate_hz: int,
    short_gap_max_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate short NaN gaps and mask long NaN gaps.

    Parameters
    ----------
    values:
        1D signal array possibly containing ``NaN`` dropouts.
    sample_rate_hz:
        Sampling rate of ``values`` [Hz].
    short_gap_max_ms:
        Maximum gap duration [ms] treated as short (interpolated).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Cleaned array (short gaps interpolated, long gaps left as ``NaN``)
        and boolean validity mask (``True`` where valid, ``False`` where long-gap masked).
    """
    n = len(values)
    out = values.astype(float).copy()
    mask = np.ones(n, dtype=bool)
    is_nan = np.isnan(out)

    if not is_nan.any():
        return out, mask

    valid_idx = np.flatnonzero(~is_nan)
    if len(valid_idx) < 2:
        mask[is_nan] = False
        return out, mask

    max_short_samples = int(round((float(short_gap_max_ms) / 1000.0) * sample_rate_hz))
    interp_all = np.interp(np.arange(n), valid_idx, out[valid_idx])

    # Identify contiguous NaN runs
    padded = np.concatenate([[False], is_nan, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    for start, end in zip(starts, ends):
        gap_len = int(end - start)
        if gap_len <= max_short_samples:
            out[start:end] = interp_all[start:end]
        else:
            out[start:end] = np.nan
            mask[start:end] = False

    return out, mask


def detect_spikes_hampel(
    values: np.ndarray,
    window_samples: int,
    n_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect and replace spikes using a Hampel (rolling median + MAD) filter."""
    s = pd.Series(values)
    med = s.rolling(window=window_samples, center=True, min_periods=1).median()
    abs_dev = (s - med).abs()
    mad = abs_dev.rolling(window=window_samples, center=True, min_periods=1).median()

    finite = values[np.isfinite(values)]
    if len(finite) > 0:
        global_med = float(np.median(finite))
        global_mad = float(np.median(np.abs(finite - global_med)))
        scale_floor = max(0.25 * 1.4826 * global_mad, 1e-6)
    else:
        scale_floor = 1e-6

    scale = np.maximum(1.4826 * mad.to_numpy(), scale_floor)
    diff = np.abs(values - med.to_numpy())
    spike_flag = np.isfinite(values) & (diff > float(n_sigma) * scale)

    cleaned = values.copy()
    cleaned[spike_flag] = med.to_numpy()[spike_flag]
    return cleaned, spike_flag


def detect_flatlines(
    values: np.ndarray,
    min_samples: int,
    tol: float,
) -> np.ndarray:
    """Detect stuck-sensor flatline segments of length >= ``min_samples``."""
    n = len(values)
    flag = np.zeros(n, dtype=bool)
    if n < min_samples:
        return flag

    finite = np.isfinite(values)
    same_as_prev = np.zeros(n, dtype=bool)
    same_as_prev[1:] = finite[1:] & finite[:-1] & (np.abs(values[1:] - values[:-1]) <= float(tol))

    padded = np.concatenate([[False], same_as_prev, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    for start, end in zip(starts, ends):
        # Include the initial sample at start - 1
        seg_start = max(0, int(start) - 1)
        if (int(end) - seg_start) >= min_samples:
            flag[seg_start:end] = True

    return flag


def detect_saturation(
    values: np.ndarray,
    sat_min: float,
    sat_max: float,
    tol: float,
) -> np.ndarray:
    """Detect samples pinned at configured sensor saturation limits."""
    finite = np.isfinite(values)
    at_min = values <= (float(sat_min) + float(tol))
    at_max = values >= (float(sat_max) - float(tol))
    return finite & (at_min | at_max)


def detect_anomalies_isolation_forest(
    values: np.ndarray,
    contamination: float,
    seed: int,
) -> np.ndarray:
    """Run Isolation Forest as a second-opinion anomaly detector on valid samples."""
    n = len(values)
    flag = np.zeros(n, dtype=bool)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if len(finite_idx) < 20:
        return flag

    y_fin = values[finite_idx]
    if float(np.std(y_fin)) < 1e-8:
        return flag

    dy_fin = np.gradient(y_fin)
    features = np.column_stack([y_fin, dy_fin])
    clf = IsolationForest(contamination=float(contamination), random_state=seed)
    preds = clf.fit_predict(features)
    flag[finite_idx[preds == -1]] = True
    return flag


def apply_butterworth_filters(
    values: np.ndarray,
    mask: np.ndarray,
    sample_rate_hz: int,
    filter_cfg: dict[str, Any],
    remove_bias: bool,
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass and optional high-pass bias removal."""
    out = values.copy()
    order = int(filter_cfg["butter_order"])
    nyq = 0.5 * float(sample_rate_hz)
    lp_norm = min(float(filter_cfg["lowpass_cutoff_hz"]) / nyq, 0.99)
    sos_lp = signal.butter(order, lp_norm, btype="low", output="sos")

    sos_hp = None
    if remove_bias:
        hp_norm = max(float(filter_cfg["highpass_cutoff_hz"]) / nyq, 1e-4)
        sos_hp = signal.butter(order, hp_norm, btype="high", output="sos")

    padded = np.concatenate([[False], mask, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    min_padlen = 3 * (2 * len(sos_lp) + 1)
    for start, end in zip(starts, ends):
        seg = out[start:end]
        if len(seg) <= min_padlen:
            continue
        filtered = signal.sosfiltfilt(sos_lp, seg)
        if sos_hp is not None:
            filtered = signal.sosfiltfilt(sos_hp, filtered)
        out[start:end] = filtered

    out[~mask] = np.nan
    return out


def _get_signal_metadata(col: str, sensors_cfg: dict[str, Any]) -> tuple[float, float, bool]:
    """Return (sat_min, sat_max, remove_bias) for a synchronized signal column."""
    if col == "imu_accel_z":
        s_cfg = sensors_cfg["imu"]
        return float(s_cfg["saturation_min"]), float(s_cfg["saturation_max"]), bool(s_cfg["remove_bias"])
    if col == "imu_gyro_y":
        s_cfg = sensors_cfg["imu"]
        return (
            float(s_cfg["gyro_saturation_min"]),
            float(s_cfg["gyro_saturation_max"]),
            bool(s_cfg["remove_bias"]),
        )
    s_cfg = sensors_cfg[col]
    return float(s_cfg["saturation_min"]), float(s_cfg["saturation_max"]), bool(s_cfg["remove_bias"])


def clean_synchronized_dataframe(
    sync_df: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Run dropout handling, anomaly detection, and filtering on synchronized signals."""
    pipe_cfg = cfg["pipeline"]
    sensors_cfg = cfg["sensors"]
    common_fs = int(pipe_cfg["common_rate_hz"])
    short_gap_max_ms = float(pipe_cfg["dropout"]["short_gap_max_ms"])
    anom_cfg = pipe_cfg["anomaly_detection"]
    filter_cfg = pipe_cfg["filtering"]

    out_df = pd.DataFrame({"time_s": sync_df["time_s"].to_numpy()})
    signal_cols = [c for c in sync_df.columns if c != "time_s"]

    for col in signal_cols:
        raw_vals = sync_df[col].to_numpy()
        sat_min, sat_max, remove_bias = _get_signal_metadata(col, sensors_cfg)

        gap_handled, mask = handle_dropouts(raw_vals, common_fs, short_gap_max_ms)
        despiked, spike_flag = detect_spikes_hampel(
            gap_handled,
            window_samples=int(anom_cfg["hampel_window_samples"]),
            n_sigma=float(anom_cfg["hampel_n_sigma"]),
        )
        flat_flag = detect_flatlines(
            gap_handled,
            min_samples=int(anom_cfg["flatline_min_samples"]),
            tol=float(anom_cfg["flatline_tol"]),
        )
        sat_flag = detect_saturation(
            gap_handled,
            sat_min=sat_min,
            sat_max=sat_max,
            tol=float(anom_cfg["saturation_tol"]),
        )
        iforest_flag = detect_anomalies_isolation_forest(
            gap_handled,
            contamination=float(anom_cfg["isolation_forest_contamination"]),
            seed=seed,
        )

        # Interpolate across saturation/flatline segments before filtering to prevent ringing
        filter_input = despiked.copy()
        fault_interp_mask = (sat_flag | flat_flag) & mask
        if fault_interp_mask.any():
            good_idx = np.flatnonzero(mask & ~fault_interp_mask)
            if len(good_idx) >= 2:
                filter_input[fault_interp_mask] = np.interp(
                    np.flatnonzero(fault_interp_mask), good_idx, filter_input[good_idx]
                )

        # Mask out detected saturation/flatline faults so downstream fusion skips them
        final_mask = mask & ~(sat_flag | flat_flag)

        filtered = apply_butterworth_filters(
            filter_input,
            mask=final_mask,
            sample_rate_hz=common_fs,
            filter_cfg=filter_cfg,
            remove_bias=remove_bias,
        )

        out_df[col] = filtered
        out_df[f"mask_{col}"] = final_mask
        out_df[f"anomaly_flag_{col}"] = spike_flag | flat_flag | sat_flag | iforest_flag

    return out_df


def process_scenario(
    sensor_dfs: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    duration_s: float,
    seed: int,
    reference_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Synchronize and clean all sensor streams for a single scenario."""
    pipe_cfg = cfg["pipeline"]
    sync_df, delays = align_and_resample_sensors(
        sensor_dfs=sensor_dfs,
        common_rate_hz=int(pipe_cfg["common_rate_hz"]),
        duration_s=duration_s,
        sync_cfg=pipe_cfg["sync"],
        sensors_cfg=cfg["sensors"],
        reference_df=reference_df,
    )
    cleaned_df = clean_synchronized_dataframe(sync_df, cfg=cfg, seed=seed)
    return cleaned_df, delays


def _clean_one_scenario(
    args: tuple[str, str, dict[str, Any], int, list[str], Path, Path]
) -> dict[str, Any]:
    scenario_id, raw_path, cfg, seed, sensor_names, measured_dir, processed_dir = args
    raw_df = pd.read_parquet(raw_path)
    t_raw = raw_df["time_s"].to_numpy()
    duration_s = float(t_raw[-1] + (t_raw[1] - t_raw[0]))

    sensor_dfs = {
        name: pd.read_parquet(measured_dir / f"{scenario_id}_{name}.parquet")
        for name in sensor_names
    }
    cleaned_df, delays = process_scenario(
        sensor_dfs=sensor_dfs,
        cfg=cfg,
        duration_s=duration_s,
        seed=seed,
        reference_df=raw_df,
    )

    out_file = processed_dir / f"{scenario_id}.parquet"
    cleaned_df.to_parquet(out_file, index=False)

    row_meta: dict[str, Any] = {
        "scenario_id": scenario_id,
        "n_samples": len(cleaned_df),
        "parquet_path": str(out_file).replace("\\", "/"),
    }
    for name, d_ms in delays.items():
        row_meta[f"est_delay_ms_{name}"] = d_ms
    return row_meta


def run_pipeline(config_path: Path | str = "configs/sensors.yaml") -> pd.DataFrame:
    """Process all measured scenarios into synchronized, cleaned parquet files."""
    cfg = load_sensor_config(config_path)
    paths = cfg["paths"]
    base_seed = int(cfg["seed"])

    raw_meta = pd.read_csv(paths["raw_metadata"])
    measured_dir = Path(paths["measured_dir"])
    processed_dir = Path(paths["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    sensor_names = list(cfg["sensors"].keys())
    tasks = [
        (
            str(row.scenario_id),
            str(row.parquet_path),
            cfg,
            base_seed + idx,
            sensor_names,
            measured_dir,
            processed_dir,
        )
        for idx, row in enumerate(raw_meta.itertuples(index=False))
    ]
    if len(tasks) <= 8:
        proc_rows = [_clean_one_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            proc_rows = list(pool.map(_clean_one_scenario, tasks, chunksize=8))

    proc_meta = pd.DataFrame(proc_rows)
    proc_meta.to_csv(paths["processed_metadata"], index=False)
    return proc_meta


if __name__ == "__main__":
    run_pipeline()

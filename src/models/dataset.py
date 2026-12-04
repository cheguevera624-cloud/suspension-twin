"""Windowed feature and label dataset builder for comfort prediction."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import signal

from src.comfort.iso2631 import crest_factor, load_comfort_config, vdv, weighted_rms


def load_models_config(config_path: Path | str = "configs/models.yaml") -> dict[str, Any]:
    """Load ML models YAML configuration from disk."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_band_powers(
    values: np.ndarray,
    fs: float,
    bands_hz: list[list[float]],
) -> dict[str, float]:
    """Compute Welch PSD integrated power in configured frequency bands."""
    nperseg = min(len(values), max(64, int(round(2.0 * fs))))
    freqs, psd = signal.welch(values, fs=fs, nperseg=nperseg)

    powers: dict[str, float] = {}
    for lo, hi in bands_hz:
        key = f"band_power_{str(lo).replace('.', '_')}_{str(hi).replace('.', '_')}"
        mask = (freqs >= float(lo)) & (freqs <= float(hi))
        if mask.sum() >= 2:
            powers[key] = float(np.trapezoid(psd[mask], freqs[mask]))
        elif mask.sum() == 1:
            df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
            powers[key] = float(psd[mask][0] * df)
        else:
            powers[key] = 0.0
    return powers


def _process_one_window_scenario(
    args: tuple[str, str, float, float, str, str, Path, Path, float, float, list[list[float]], dict[str, Any], int]
) -> list[dict[str, Any]]:
    sid, raw_parquet_path, speed_kmh, sprung_mass_kg, damping_setting, road_class, processed_dir, fused_dir, window_s, stride_s, bands_hz, wk_cfg, min_valid = args
    raw_df = pd.read_parquet(raw_parquet_path)
    proc_df = pd.read_parquet(processed_dir / f"{sid}.parquet")
    fused_df = pd.read_parquet(fused_dir / f"{sid}.parquet")

    t_raw = raw_df["time_s"].to_numpy()
    fs_raw = 1.0 / float(t_raw[1] - t_raw[0])
    t_fused = fused_df["time_s"].to_numpy()
    fs_fused = 1.0 / float(t_fused[1] - t_fused[0])

    duration_s = float(t_raw[-1] + (t_raw[1] - t_raw[0]))
    starts = np.arange(0.0, duration_s - window_s + 1e-9, stride_s)
    std_cols = ["std_z_s", "std_z_s_dot", "std_z_u", "std_z_u_dot", "std_z_r"]
    rows: list[dict[str, Any]] = []

    for w_idx, t_start in enumerate(starts):
        t_start = float(t_start)
        t_end = t_start + window_s

        raw_win = raw_df[(raw_df["time_s"] >= t_start) & (raw_df["time_s"] < t_end)]
        proc_win = proc_df[(proc_df["time_s"] >= t_start) & (proc_df["time_s"] < t_end)]
        fused_win = fused_df[(fused_df["time_s"] >= t_start) & (fused_df["time_s"] < t_end)]

        if len(raw_win) < min_valid or len(fused_win) < min_valid:
            continue

        acc_true = raw_win["body_acc_m_s2"].to_numpy()
        aw_true = weighted_rms(acc_true, fs_raw, wk_cfg, min_valid_samples=min_valid)
        vdv_true = vdv(acc_true, fs_raw, wk_cfg, min_valid_samples=min_valid)

        acc_fused = fused_win["body_acc_est"].to_numpy()
        susp_fused = fused_win["suspension_travel_est"].to_numpy()

        aw_fused = weighted_rms(acc_fused, fs_fused, wk_cfg, min_valid_samples=min_valid)
        vdv_fused = vdv(acc_fused, fs_fused, wk_cfg, min_valid_samples=min_valid)
        crest_fused = crest_factor(acc_fused, fs_fused, wk_cfg, min_valid_samples=min_valid)
        band_powers = compute_band_powers(acc_fused, fs_fused, bands_hz)

        susp_rms = float(np.sqrt(np.mean(susp_fused**2)))
        mean_kf_std = float(np.mean(fused_win[std_cols].to_numpy()))
        valid_frac = float(proc_win["mask_body_acc"].to_numpy(dtype=bool).mean())
        nis_vals = fused_win["nis"].to_numpy()
        nis_valid = fused_win["nis_dof"].to_numpy() > 0
        mean_nis = float(np.nanmean(nis_vals[nis_valid])) if nis_valid.any() else float("nan")
        pct_nis_in_b = (
            float(100.0 * np.mean(fused_win["nis_in_bounds"].to_numpy(dtype=bool)[nis_valid]))
            if nis_valid.any()
            else 0.0
        )

        rows.append(
            {
                "scenario_id": sid,
                "window_idx": w_idx,
                "t_start_s": t_start,
                "t_end_s": t_end,
                "aw_true": aw_true,
                "vdv_true": vdv_true,
                "aw_fused": aw_fused,
                **band_powers,
                "crest_fused": crest_fused,
                "vdv_fused": vdv_fused,
                "susp_travel_rms_fused": susp_rms,
                "mean_kalman_std": mean_kf_std,
                "valid_fraction": valid_frac,
                "mean_nis": mean_nis,
                "pct_nis_in_bounds": pct_nis_in_b,
                "speed_kmh": speed_kmh,
                "sprung_mass_kg": sprung_mass_kg,
                "damping_setting": damping_setting,
                "road_class": road_class,
            }
        )
    return rows


def build_window_dataset(config_path: Path | str = "configs/models.yaml") -> pd.DataFrame:
    """Build non-overlapping windowed features (fused) and labels (clean ground truth)."""
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    comfort_cfg = load_comfort_config(paths["comfort_config"])
    wk_cfg = comfort_cfg["wk_filter"]
    min_valid = int(comfort_cfg["metrics"]["min_valid_samples"])

    window_s = float(cfg["windowing"]["window_s"])
    stride_s = float(cfg["windowing"].get("stride_s", window_s))
    bands_hz: list[list[float]] = cfg["features"]["band_power_hz"]

    comfort_df = pd.read_parquet(paths["comfort_table"])
    raw_meta = pd.read_csv(paths["raw_metadata"])[["scenario_id", "parquet_path"]].rename(
        columns={"parquet_path": "raw_parquet_path"}
    )
    meta = comfort_df.merge(raw_meta, on="scenario_id", how="inner")

    processed_dir = Path(paths["processed_dir"])
    fused_dir = Path(paths["fused_dir"])
    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(row.scenario_id),
            str(row.raw_parquet_path),
            float(row.speed_kmh),
            float(row.sprung_mass_kg),
            str(row.damping_setting),
            str(row.road_class),
            processed_dir,
            fused_dir,
            window_s,
            stride_s,
            bands_hz,
            wk_cfg,
            min_valid,
        )
        for row in meta.itertuples(index=False)
    ]
    if len(tasks) <= 8:
        nested = [_process_one_window_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            nested = list(pool.map(_process_one_window_scenario, tasks, chunksize=8))

    rows = [r for sub in nested for r in sub]
    dataset_df = pd.DataFrame(rows)
    dataset_df.to_parquet(paths["dataset_path"], index=False)
    return dataset_df


if __name__ == "__main__":
    build_window_dataset()

"""Batch computation of ISO 2631-1 comfort metrics across scenarios."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.comfort.iso2631 import (
    apply_wk_filter,
    comfort_class,
    crest_factor,
    load_comfort_config,
    mtvv,
    vdv,
    weighted_rms,
)


def _comfort_one_scenario(
    args: tuple[str, str, str, float, float, str, Path, Path, dict[str, Any], int, float, dict[str, float]]
) -> dict[str, Any] | None:
    sid, raw_path, road_class, speed_kmh, sprung_mass_kg, damping_setting, measured_dir, fused_dir, wk_cfg, min_valid, mtvv_win, thresholds = args
    meas_path = measured_dir / f"{sid}_body_acc.parquet"
    fused_path = fused_dir / f"{sid}.parquet"
    if not meas_path.exists() or not fused_path.exists():
        return None

    raw_df = pd.read_parquet(raw_path)
    meas_df = pd.read_parquet(meas_path)
    fused_df = pd.read_parquet(fused_path)

    t_raw = raw_df["time_s"].to_numpy()
    fs_raw = 1.0 / float(t_raw[1] - t_raw[0])
    acc_true = raw_df["body_acc_m_s2"].to_numpy()

    t_meas = meas_df["time_s"].to_numpy()
    fs_meas = 1.0 / float(t_meas[1] - t_meas[0])
    acc_raw = meas_df["body_acc"].to_numpy()

    t_fused = fused_df["time_s"].to_numpy()
    fs_fused = 1.0 / float(t_fused[1] - t_fused[0])
    acc_fused = fused_df["body_acc_est"].to_numpy()

    aw_true = weighted_rms(acc_true, fs_raw, wk_cfg, min_valid_samples=min_valid)
    vdv_true = vdv(acc_true, fs_raw, wk_cfg, min_valid_samples=min_valid)
    crest_true = crest_factor(acc_true, fs_raw, wk_cfg, min_valid_samples=min_valid)
    mtvv_true = mtvv(acc_true, fs_raw, wk_cfg, window_s=mtvv_win, min_valid_samples=min_valid)

    _, valid_frac_meas = apply_wk_filter(acc_raw, fs_meas, wk_cfg, min_valid_samples=min_valid)
    aw_raw = weighted_rms(acc_raw, fs_meas, wk_cfg, min_valid_samples=min_valid)
    aw_fused = weighted_rms(acc_fused, fs_fused, wk_cfg, min_valid_samples=min_valid)
    vdv_fused = vdv(acc_fused, fs_fused, wk_cfg, min_valid_samples=min_valid)

    return {
        "scenario_id": sid,
        "road_class": road_class,
        "speed_kmh": speed_kmh,
        "sprung_mass_kg": sprung_mass_kg,
        "damping_setting": damping_setting,
        "aw_true": aw_true,
        "vdv_true": vdv_true,
        "crest_true": crest_true,
        "mtvv_true": mtvv_true,
        "comfort_class_true": comfort_class(aw_true, thresholds),
        "aw_raw": aw_raw,
        "aw_fused": aw_fused,
        "vdv_fused": vdv_fused,
        "valid_fraction": float(valid_frac_meas),
    }


def compute_all_comfort_metrics(
    config_path: Path | str = "configs/comfort.yaml",
) -> pd.DataFrame:
    """Compute ISO 2631-1 metrics for clean, measured, and fused body acceleration."""
    cfg = load_comfort_config(config_path)
    paths = cfg["paths"]
    wk_cfg = cfg["wk_filter"]
    metrics_cfg = cfg["metrics"]
    thresholds = cfg["comfort_thresholds_m_s2"]
    min_valid = int(metrics_cfg["min_valid_samples"])
    mtvv_win = float(metrics_cfg["mtvv_window_s"])

    raw_meta = pd.read_csv(paths["raw_metadata"])
    measured_dir = Path(paths["measured_dir"])
    fused_dir = Path(paths["fused_dir"])
    comfort_dir = Path(paths["comfort_dir"])
    comfort_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(row.scenario_id),
            str(row.parquet_path),
            str(row.road_class),
            float(row.speed_kmh),
            float(row.sprung_mass_kg),
            str(row.damping_setting),
            measured_dir,
            fused_dir,
            wk_cfg,
            min_valid,
            mtvv_win,
            thresholds,
        )
        for row in raw_meta.itertuples(index=False)
    ]
    if len(tasks) <= 8:
        res = [_comfort_one_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            res = list(pool.map(_comfort_one_scenario, tasks, chunksize=8))

    rows = [r for r in res if r is not None]
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(paths["comfort_table"], index=False)
    return out_df


if __name__ == "__main__":
    compute_all_comfort_metrics()

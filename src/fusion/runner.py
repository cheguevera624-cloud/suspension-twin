"""Batch Kalman fusion runner, NEES consistency checks, and summary reporter."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.fusion.kalman import build_noise_matrices, run_kalman_filter
from src.fusion.state_space import build_discrete_state_space, check_observability


def _load_yaml(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_nees(
    x_est: np.ndarray,
    P_est: np.ndarray,
    gt_susp_travel: np.ndarray,
    gt_road_elev: np.ndarray,
) -> np.ndarray:
    """Compute 2-DOF Normalized Estimation Error Squared (NEES) against ground truth."""
    C_gt = np.array(
        [
            [1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    y_true = np.column_stack([gt_susp_travel, gt_road_elev])
    y_est = x_est @ C_gt.T
    err = y_true - y_est

    n_steps = len(x_est)
    nees = np.full(n_steps, np.nan, dtype=float)
    for k in range(n_steps):
        P_sub = C_gt @ P_est[k] @ C_gt.T
        if np.linalg.cond(P_sub) < 1e12:
            nees[k] = float(err[k] @ np.linalg.solve(P_sub, err[k]))
    return nees


def fuse_scenario(
    proc_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    sprung_mass_kg: float,
    damping_setting: str,
    speed_kmh: float,
    fusion_cfg: dict[str, Any],
    scenarios_cfg: dict[str, Any],
    sensors_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Kalman fusion + RTS smoothing and consistency checks for one scenario."""
    t_proc = proc_df["time_s"].to_numpy()
    dt = float(t_proc[1] - t_proc[0])

    ss_obs_before = build_discrete_state_space(
        vehicle_cfg=scenarios_cfg["vehicle"],
        dt=dt,
        sprung_mass_kg=sprung_mass_kg,
        damping_setting=damping_setting,
        road_decay_rate=0.0,
    )
    obs_before = check_observability(
        ss_obs_before.F,
        ss_obs_before.H,
        tol=float(fusion_cfg["state_space"]["observability_tol"]),
    )
    ss = build_discrete_state_space(
        vehicle_cfg=scenarios_cfg["vehicle"],
        dt=dt,
        sprung_mass_kg=sprung_mass_kg,
        damping_setting=damping_setting,
        road_decay_rate=float(fusion_cfg["kalman"].get("road_decay_rate", 0.0)),
    )
    obs_after = check_observability(
        ss.F, ss.H, tol=float(fusion_cfg["state_space"]["observability_tol"])
    )

    meas_names: list[str] = list(fusion_cfg["state_space"]["measurements"])
    measurements = np.column_stack([proc_df[m].to_numpy() for m in meas_names])
    valid_masks = np.column_stack(
        [
            proc_df[f"mask_{m}"].to_numpy(dtype=bool)
            & ~proc_df[f"anomaly_flag_{m}"].to_numpy(dtype=bool)
            for m in meas_names
        ]
    )

    if "vehicle_speed" in proc_df.columns and "mask_vehicle_speed" in proc_df.columns:
        v_mask = proc_df["mask_vehicle_speed"].to_numpy(dtype=bool)
        v_vals = proc_df["vehicle_speed"].to_numpy()
        speed_ms = float(np.nanmedian(v_vals[v_mask])) if v_mask.any() else float(speed_kmh) / 3.6
    else:
        speed_ms = float(speed_kmh) / 3.6

    signal_stds = {
        m: float(np.nanstd(measurements[valid_masks[:, i], i]))
        if valid_masks[:, i].any()
        else 0.0
        for i, m in enumerate(meas_names)
    }
    P0, Q, R = build_noise_matrices(
        fusion_cfg, sensors_cfg, speed_ms=speed_ms, signal_stds=signal_stds
    )
    gate_d2 = fusion_cfg["kalman"].get("joint_nis_gate_d2")
    kf_out = run_kalman_filter(
        ss=ss,
        measurements=measurements,
        valid_masks=valid_masks,
        P0=P0,
        Q=Q,
        R=R,
        chi2_alpha=float(fusion_cfg["consistency"]["chi2_alpha"]),
        use_rts=bool(fusion_cfg["kalman"]["use_rts_smoother"]),
        joint_nis_gate_d2=float(gate_d2) if gate_d2 is not None else None,
    )

    x_est = kf_out["x_smooth"]
    P_est = kf_out["P_smooth"]
    P_filt = kf_out["P_filt"]

    y_est = x_est @ ss.H.T
    stds = np.sqrt(np.maximum(np.diagonal(P_est, axis1=1, axis2=2), 0.0))
    stds_filt = np.sqrt(np.maximum(np.diagonal(P_filt, axis1=1, axis2=2), 0.0))

    # Interpolate ground truth to common timeline
    t_raw = raw_df["time_s"].to_numpy()
    gt_road = np.interp(t_proc, t_raw, raw_df["road_elevation_m"].to_numpy())
    gt_susp = np.interp(t_proc, t_raw, raw_df["suspension_travel_m"].to_numpy())
    gt_body_acc = np.interp(t_proc, t_raw, raw_df["body_acc_m_s2"].to_numpy())
    gt_wheel_acc = np.interp(t_proc, t_raw, raw_df["wheel_acc_m_s2"].to_numpy())

    nees = compute_nees(x_est, P_est, gt_susp, gt_road)

    fused_df = pd.DataFrame({"time_s": t_proc})
    for i, s_name in enumerate(ss.state_names):
        fused_df[s_name] = x_est[:, i]
        fused_df[f"std_{s_name}"] = stds[:, i]
        fused_df[f"std_filt_{s_name}"] = stds_filt[:, i]

    fused_df["body_acc_est"] = y_est[:, 0]
    fused_df["wheel_acc_est"] = y_est[:, 1]
    fused_df["suspension_travel_est"] = y_est[:, 2]
    fused_df["nis"] = kf_out["nis"]
    fused_df["nis_dof"] = kf_out["nis_dof"]
    fused_df["nis_lower"] = kf_out["nis_lower"]
    fused_df["nis_upper"] = kf_out["nis_upper"]
    fused_df["nis_in_bounds"] = kf_out["nis_in_bounds"]
    fused_df["nees"] = nees

    nis_valid = kf_out["nis_dof"] > 0
    summary = {
        "rmse_road_elevation_m": float(np.sqrt(np.mean((x_est[:, 4] - gt_road) ** 2))),
        "rmse_suspension_travel_m": float(np.sqrt(np.mean((y_est[:, 2] - gt_susp) ** 2))),
        "rmse_body_acc_m_s2": float(np.sqrt(np.mean((y_est[:, 0] - gt_body_acc) ** 2))),
        "rmse_wheel_acc_m_s2": float(np.sqrt(np.mean((y_est[:, 1] - gt_wheel_acc) ** 2))),
        "mean_nis": float(np.nanmean(kf_out["nis"][nis_valid])) if nis_valid.any() else np.nan,
        "pct_nis_in_bounds": float(100.0 * np.mean(kf_out["nis_in_bounds"][nis_valid]))
        if nis_valid.any()
        else np.nan,
        "mean_nees": float(np.nanmean(nees)),
        "obs_rank_before": int(obs_before["rank"]),
        "obs_rank_after": int(obs_after["rank"]),
        "road_observable": bool(obs_after["road_observable"]),
    }
    return fused_df, summary


def _fuse_one_scenario(
    args: tuple[str, str, str, float, str, float, dict[str, Any], dict[str, Any], dict[str, Any], Path, Path]
) -> dict[str, Any]:
    sid, raw_path, road_class, speed_kmh, damping_setting, sprung_mass_kg, fusion_cfg, scenarios_cfg, sensors_cfg, processed_dir, fused_dir = args
    proc_df = pd.read_parquet(processed_dir / f"{sid}.parquet")
    raw_df = pd.read_parquet(raw_path)

    fused_df, stats = fuse_scenario(
        proc_df=proc_df,
        raw_df=raw_df,
        sprung_mass_kg=sprung_mass_kg,
        damping_setting=damping_setting,
        speed_kmh=speed_kmh,
        fusion_cfg=fusion_cfg,
        scenarios_cfg=scenarios_cfg,
        sensors_cfg=sensors_cfg,
    )

    out_path = fused_dir / f"{sid}.parquet"
    fused_df.to_parquet(out_path, index=False)

    return {
        "scenario_id": sid,
        "road_class": road_class,
        "speed_kmh": speed_kmh,
        "parquet_path": str(out_path).replace("\\", "/"),
        **stats,
    }


def run_fusion(config_path: Path | str = "configs/fusion.yaml") -> pd.DataFrame:
    """Run Kalman fusion across all processed scenarios and save outputs + summary CSV."""
    fusion_cfg = _load_yaml(config_path)
    paths = fusion_cfg["paths"]
    scenarios_cfg = _load_yaml(paths["scenarios_config"])
    sensors_cfg = _load_yaml(paths["sensors_config"])["sensors"]

    raw_meta = pd.read_csv(paths["raw_metadata"])
    processed_dir = Path(paths["processed_dir"])
    fused_dir = Path(paths["fused_dir"])
    fused_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(row.scenario_id),
            str(row.parquet_path),
            str(row.road_class),
            float(row.speed_kmh),
            str(row.damping_setting),
            float(row.sprung_mass_kg),
            fusion_cfg,
            scenarios_cfg,
            sensors_cfg,
            processed_dir,
            fused_dir,
        )
        for row in raw_meta.itertuples(index=False)
    ]
    if len(tasks) <= 8:
        summary_rows = [_fuse_one_scenario(t) for t in tasks]
    else:
        max_workers = min(os.cpu_count() or 4, 12)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            summary_rows = list(pool.map(_fuse_one_scenario, tasks, chunksize=8))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(paths["fusion_summary"], index=False)
    return summary_df


if __name__ == "__main__":
    run_fusion()

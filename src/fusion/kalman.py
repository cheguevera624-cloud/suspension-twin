"""Kalman filter and RTS smoother for quarter-car sensor fusion."""

from typing import Any

import numpy as np
from scipy.stats import chi2

from src.fusion.state_space import QuarterCarStateSpace


def build_noise_matrices(
    fusion_cfg: dict[str, Any],
    sensors_cfg: dict[str, Any],
    speed_ms: float | None = None,
    signal_stds: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct initial covariance P0, process noise Q, and measurement noise R."""
    k_cfg = fusion_cfg["kalman"]
    p0_diag = [float(v) for v in k_cfg["initial_covariance_diag"]]

    q_cfg = k_cfg["process_noise_diag"]
    ref_speed = float(k_cfg["reference_speed_ms"])
    speed_factor = 1.0 if speed_ms is None else max(float(speed_ms), 1.0) / ref_speed
    q_r = float(q_cfg["z_r_base"]) * speed_factor
    if signal_stds is not None and "suspension_travel" in signal_stds:
        s_susp = float(signal_stds["suspension_travel"])
        q_r = max(
            float(k_cfg.get("road_q_min", 1e-7)),
            float(k_cfg.get("road_q_from_susp_var_scale", 0.05)) * (s_susp**2),
        )
        p0_diag[4] = max(1e-5, float(k_cfg.get("road_p0_from_susp_var_scale", 2.0)) * (s_susp**2))

    p0 = np.diag(p0_diag)
    q_diag = [
        float(q_cfg["z_s"]),
        float(q_cfg["z_s_dot"]),
        float(q_cfg["z_u"]),
        float(q_cfg["z_u_dot"]),
        q_r,
    ]
    q_mat = np.diag(q_diag)

    meas_names: list[str] = list(fusion_cfg["state_space"]["measurements"])
    scale_map: dict[str, float] = k_cfg["measurement_noise_scale"]
    rel_err_map: dict[str, float] = k_cfg.get("measurement_rel_err_std", {})
    min_map: dict[str, float] = k_cfg["min_measurement_noise"]

    r_diag = []
    for name in meas_names:
        noise_std = float(sensors_cfg[name]["noise_std"])
        var = (noise_std**2) * float(scale_map[name])
        if signal_stds is not None and name in signal_stds and name in rel_err_map:
            var += (float(rel_err_map[name]) * float(signal_stds[name])) ** 2
        r_diag.append(max(var, float(min_map[name])))
    r_mat = np.diag(r_diag)

    return p0, q_mat, r_mat


def _rts_smooth(
    F: np.ndarray,
    x_filt: np.ndarray,
    P_filt: np.ndarray,
    x_pred: np.ndarray,
    P_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Rauch-Tung-Striebel backward smoothing pass."""
    n_steps = len(x_filt)
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()

    n_states = F.shape[0]
    reg = 1e-9 * np.eye(n_states)
    for k in range(n_steps - 2, -1, -1):
        p_next_pred = P_pred[k + 1]
        gain = np.linalg.solve(p_next_pred + reg, F @ P_filt[k]).T
        x_smooth[k] = x_filt[k] + gain @ (x_smooth[k + 1] - x_pred[k + 1])
        p_s = P_filt[k] + gain @ (P_smooth[k + 1] - p_next_pred) @ gain.T
        P_smooth[k] = 0.5 * (p_s + p_s.T)

    return x_smooth, P_smooth


def run_kalman_filter(
    ss: QuarterCarStateSpace,
    measurements: np.ndarray,
    valid_masks: np.ndarray,
    P0: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    chi2_alpha: float = 0.05,
    use_rts: bool = True,
    joint_nis_gate_d2: float | None = None,
) -> dict[str, np.ndarray]:
    """Run linear Kalman filter (and optional RTS smoother) with selective updates.

    Parameters
    ----------
    ss:
        Discretized quarter-car state-space matrices.
    measurements:
        Array of shape ``(N, M)`` matching ``ss.meas_names``.
    valid_masks:
        Boolean array of shape ``(N, M)``. Only ``True`` entries are used in updates;
        masked or anomalous measurements are skipped (predict-only).
    P0, Q, R:
        Initial state covariance, process noise covariance, and measurement noise covariance.
    chi2_alpha:
        Two-sided significance level for chi-square NIS bounds.
    use_rts:
        Whether to run the offline RTS smoother backward pass.

    Returns
    -------
    dict[str, np.ndarray]
        Filtered and smoothed states/covariances and NIS consistency arrays.
    """
    n_steps = measurements.shape[0]
    n_states = ss.F.shape[0]
    eye_n = np.eye(n_states)

    x_filt = np.zeros((n_steps, n_states), dtype=float)
    P_filt = np.zeros((n_steps, n_states, n_states), dtype=float)
    x_pred_arr = np.zeros((n_steps, n_states), dtype=float)
    P_pred_arr = np.zeros((n_steps, n_states, n_states), dtype=float)

    nis = np.full(n_steps, np.nan, dtype=float)
    nis_dof = np.zeros(n_steps, dtype=int)

    x_curr = np.zeros(n_states, dtype=float)
    P_curr = P0.copy()

    for k in range(n_steps):
        if k == 0:
            x_pred = x_curr.copy()
            P_pred = P_curr.copy()
        else:
            x_pred = ss.F @ x_curr
            P_pred = ss.F @ P_curr @ ss.F.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)

        x_pred_arr[k] = x_pred
        P_pred_arr[k] = P_pred

        active = np.flatnonzero(valid_masks[k] & np.isfinite(measurements[k]))
        if len(active) > 0:
            H_k = ss.H[active, :]
            R_k = R[np.ix_(active, active)]
            z_k = measurements[k, active]

            nu = z_k - H_k @ x_pred
            S = H_k @ P_pred @ H_k.T + R_k
            S_inv = np.linalg.solve(S, np.eye(len(active)))
            d2 = float(nu @ S_inv @ nu)

            if joint_nis_gate_d2 is not None and d2 > float(joint_nis_gate_d2):
                x_curr = x_pred
                P_curr = P_pred
            else:
                nis[k] = d2
                nis_dof[k] = len(active)

                K = P_pred @ H_k.T @ S_inv
                x_curr = x_pred + K @ nu
                I_KH = eye_n - K @ H_k
                P_curr = I_KH @ P_pred @ I_KH.T + K @ R_k @ K.T
                P_curr = 0.5 * (P_curr + P_curr.T)
        else:
            x_curr = x_pred
            P_curr = P_pred

        x_filt[k] = x_curr
        P_filt[k] = P_curr

    if use_rts:
        x_smooth, P_smooth = _rts_smooth(ss.F, x_filt, P_filt, x_pred_arr, P_pred_arr)
    else:
        x_smooth, P_smooth = x_filt.copy(), P_filt.copy()

    nis_lower = np.full(n_steps, np.nan, dtype=float)
    nis_upper = np.full(n_steps, np.nan, dtype=float)
    nis_in_bounds = np.zeros(n_steps, dtype=bool)

    for dof in np.unique(nis_dof):
        if dof <= 0:
            continue
        lo = float(chi2.ppf(chi2_alpha / 2.0, df=int(dof)))
        hi = float(chi2.ppf(1.0 - chi2_alpha / 2.0, df=int(dof)))
        idx = nis_dof == dof
        nis_lower[idx] = lo
        nis_upper[idx] = hi
        nis_in_bounds[idx] = (nis[idx] >= lo) & (nis[idx] <= hi)

    return {
        "x_filt": x_filt,
        "P_filt": P_filt,
        "x_smooth": x_smooth,
        "P_smooth": P_smooth,
        "nis": nis,
        "nis_dof": nis_dof,
        "nis_lower": nis_lower,
        "nis_upper": nis_upper,
        "nis_in_bounds": nis_in_bounds,
    }

"""Unit tests for Phase 3 state-space model, Kalman filter, RTS smoother, and consistency."""

from pathlib import Path

import numpy as np
import yaml

from src.fusion.kalman import build_noise_matrices, run_kalman_filter
from src.fusion.state_space import build_discrete_state_space, check_observability

FUSION_CFG_PATH = Path("configs/fusion.yaml")
SCENARIOS_CFG_PATH = Path("configs/scenarios.yaml")
SENSORS_CFG_PATH = Path("configs/sensors.yaml")


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _simulate_discrete_ground_truth(
    ss,
    n_steps: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a clean discrete trajectory from the state-space model."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_steps, 5), dtype=float)
    t = np.arange(n_steps) * ss.dt
    # Smooth oscillatory road increment
    road_profile = 0.015 * np.sin(2.0 * np.pi * 1.5 * t) + 0.005 * np.sin(2.0 * np.pi * 4.0 * t)
    for k in range(1, n_steps):
        x[k] = ss.F @ x[k - 1]
        x[k, 4] = road_profile[k]
    y = x @ ss.H.T
    return x, y


def test_observability_rank_reported() -> None:
    """Verify observability check computes rank 4/5 (DC offset unobservable)."""
    fusion_cfg = _load(FUSION_CFG_PATH)
    scenarios_cfg = _load(SCENARIOS_CFG_PATH)
    ss = build_discrete_state_space(scenarios_cfg["vehicle"], dt=0.005)
    obs = check_observability(ss.F, ss.H, tol=float(fusion_cfg["state_space"]["observability_tol"]))

    assert obs["n_states"] == 5
    assert obs["rank"] == 4
    assert obs["road_observable"] is False


def test_no_noise_no_dropout_near_zero_rmse() -> None:
    """On a noiseless, dropout-free trajectory, state RMSE is near zero."""
    fusion_cfg = _load(FUSION_CFG_PATH)
    scenarios_cfg = _load(SCENARIOS_CFG_PATH)
    sensors_cfg = _load(SENSORS_CFG_PATH)["sensors"]

    ss = build_discrete_state_space(scenarios_cfg["vehicle"], dt=0.005)
    n_steps = 600
    x_true, y_true = _simulate_discrete_ground_truth(ss, n_steps=n_steps)

    P0, Q, _ = build_noise_matrices(fusion_cfg, sensors_cfg, speed_ms=16.67)
    R_tiny = np.diag([1e-8, 1e-8, 1e-10])
    valid_masks = np.ones((n_steps, 3), dtype=bool)

    out = run_kalman_filter(ss, y_true, valid_masks, P0, Q, R_tiny, use_rts=True)
    x_est = out["x_smooth"]

    # Skip initial transient (first 20 steps)
    susp_est = x_est[20:, 0] - x_est[20:, 2]
    susp_true = x_true[20:, 0] - x_true[20:, 2]
    assert np.sqrt(np.mean((susp_est - susp_true) ** 2)) < 1e-4
    assert np.sqrt(np.mean((x_est[20:, 4] - x_true[20:, 4]) ** 2)) < 5e-4


def test_dropout_grows_covariance_and_recovers() -> None:
    """During a long dropout, covariance grows, then shrinks after measurements return."""
    fusion_cfg = _load(FUSION_CFG_PATH)
    scenarios_cfg = _load(SCENARIOS_CFG_PATH)
    sensors_cfg = _load(SENSORS_CFG_PATH)["sensors"]

    ss = build_discrete_state_space(scenarios_cfg["vehicle"], dt=0.005)
    n_steps = 500
    _, y_true = _simulate_discrete_ground_truth(ss, n_steps=n_steps)
    P0, Q, R = build_noise_matrices(fusion_cfg, sensors_cfg, speed_ms=16.67)

    valid_masks = np.ones((n_steps, 3), dtype=bool)
    # Long dropout across all 3 sensors from k=200 to k=300
    valid_masks[200:300, :] = False

    out = run_kalman_filter(ss, y_true, valid_masks, P0, Q, R, use_rts=False)
    P_filt = out["P_filt"]

    var_before = float(np.trace(P_filt[199]))
    var_during_end = float(np.trace(P_filt[299]))
    var_after = float(np.trace(P_filt[350]))

    assert var_during_end > var_before
    assert var_after < var_during_end


def test_spike_flagged_samples_do_not_move_estimate() -> None:
    """Spike-flagged samples must be skipped so they do not alter the estimate."""
    fusion_cfg = _load(FUSION_CFG_PATH)
    scenarios_cfg = _load(SCENARIOS_CFG_PATH)
    sensors_cfg = _load(SENSORS_CFG_PATH)["sensors"]

    ss = build_discrete_state_space(scenarios_cfg["vehicle"], dt=0.005)
    n_steps = 300
    _, y_true = _simulate_discrete_ground_truth(ss, n_steps=n_steps)
    P0, Q, R = build_noise_matrices(fusion_cfg, sensors_cfg, speed_ms=16.67)

    valid_masks = np.ones((n_steps, 3), dtype=bool)
    valid_masks[150, 0] = False  # flagged spike on body_acc

    y_clean = y_true.copy()
    y_spiked = y_true.copy()
    y_spiked[150, 0] += 500.0  # huge unphysical spike

    out_clean = run_kalman_filter(ss, y_clean, valid_masks, P0, Q, R, use_rts=True)
    out_spiked = run_kalman_filter(ss, y_spiked, valid_masks, P0, Q, R, use_rts=True)

    assert np.allclose(out_clean["x_smooth"], out_spiked["x_smooth"])


def test_mean_nis_consistent_and_fused_beats_noisy_sensor() -> None:
    """Verify mean NIS is close to measurement DOF (3) and fused RMSE < noisy sensor RMSE."""
    fusion_cfg = _load(FUSION_CFG_PATH)
    scenarios_cfg = _load(SCENARIOS_CFG_PATH)
    sensors_cfg = _load(SENSORS_CFG_PATH)["sensors"]

    ss = build_discrete_state_space(scenarios_cfg["vehicle"], dt=0.005)
    n_steps = 1000
    rng = np.random.default_rng(int(fusion_cfg["seed"]))

    # Generate trajectory from exact state-space model with process noise Q_true
    P0, Q, R = build_noise_matrices(fusion_cfg, sensors_cfg, speed_ms=16.67)
    x_true = np.zeros((n_steps, 5), dtype=float)
    for k in range(1, n_steps):
        w_k = rng.multivariate_normal(np.zeros(5), Q)
        x_true[k] = ss.F @ x_true[k - 1] + w_k

    y_true = x_true @ ss.H.T
    v_noise = rng.multivariate_normal(np.zeros(3), R, size=n_steps)
    y_noisy = y_true + v_noise
    valid_masks = np.ones((n_steps, 3), dtype=bool)

    out = run_kalman_filter(ss, y_noisy, valid_masks, P0, Q, R, use_rts=True)
    mean_nis = float(np.nanmean(out["nis"]))
    # Expected E[NIS] = 3.0; allow reasonable statistical tolerance [2.0, 4.0]
    assert 2.0 <= mean_nis <= 4.0

    y_fused = out["x_smooth"] @ ss.H.T
    rmse_noisy_body = float(np.sqrt(np.mean((y_noisy[:, 0] - y_true[:, 0]) ** 2)))
    rmse_fused_body = float(np.sqrt(np.mean((y_fused[:, 0] - y_true[:, 0]) ** 2)))
    assert rmse_fused_body < rmse_noisy_body

"""Discretized 2-DOF quarter-car state-space model with augmented road state."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class QuarterCarStateSpace:
    """Discrete-time linear state-space matrices for the augmented quarter-car."""

    A_c: np.ndarray
    F: np.ndarray
    H: np.ndarray
    dt: float
    state_names: tuple[str, ...]
    meas_names: tuple[str, ...]


def build_discrete_state_space(
    vehicle_cfg: dict[str, Any],
    dt: float,
    sprung_mass_kg: float | None = None,
    damping_setting: str = "medium",
    road_decay_rate: float = 0.0,
) -> QuarterCarStateSpace:
    """Build and discretize the 5-state quarter-car + random-walk road model.

    State vector: ``[z_s, z_s_dot, z_u, z_u_dot, z_r]``.
    Measurements: ``[body_acc, wheel_acc, suspension_travel]``.
    """
    m_s = (
        float(vehicle_cfg["sprung_mass_kg"]["nominal"])
        if sprung_mass_kg is None
        else float(sprung_mass_kg)
    )
    m_u = float(vehicle_cfg["unsprung_mass_kg"])
    k_s = float(vehicle_cfg["suspension_stiffness_n_m"])
    c_s = float(vehicle_cfg["damping_settings"][damping_setting])
    k_t = float(vehicle_cfg["tire_stiffness_n_m"])

    A_c = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [-k_s / m_s, -c_s / m_s, k_s / m_s, c_s / m_s, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [k_s / m_u, c_s / m_u, -(k_s + k_t) / m_u, -c_s / m_u, k_t / m_u],
            [0.0, 0.0, 0.0, 0.0, -float(road_decay_rate)],
        ],
        dtype=float,
    )

    F = expm(A_c * float(dt))

    H = np.array(
        [
            [-k_s / m_s, -c_s / m_s, k_s / m_s, c_s / m_s, 0.0],
            [k_s / m_u, c_s / m_u, -(k_s + k_t) / m_u, -c_s / m_u, k_t / m_u],
            [1.0, 0.0, -1.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    return QuarterCarStateSpace(
        A_c=A_c,
        F=F,
        H=H,
        dt=float(dt),
        state_names=("z_s", "z_s_dot", "z_u", "z_u_dot", "z_r"),
        meas_names=("body_acc", "wheel_acc", "suspension_travel"),
    )


def check_observability(
    F: np.ndarray,
    H: np.ndarray,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Compute the observability matrix rank and report road-state observability."""
    n_states = F.shape[0]
    blocks = []
    HF_pow = H.copy()
    for _ in range(n_states):
        blocks.append(HF_pow)
        HF_pow = HF_pow @ F
    obs_matrix = np.vstack(blocks)
    rank = int(np.linalg.matrix_rank(obs_matrix, tol=tol))
    singular_values = np.linalg.svd(obs_matrix, compute_uv=False)

    return {
        "rank": rank,
        "n_states": n_states,
        "full_rank": rank == n_states,
        "road_observable": rank == n_states,
        "min_singular_value": float(singular_values[-1]),
    }

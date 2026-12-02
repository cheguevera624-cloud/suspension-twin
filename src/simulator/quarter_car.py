"""Quarter-car suspension physical simulator and digital twin."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class QuarterCarParams:
    """Physical parameters for a 2-DOF quarter-car suspension model."""

    sprung_mass_kg: float
    unsprung_mass_kg: float
    suspension_stiffness_n_m: float
    suspension_damping_n_s_m: float
    tire_stiffness_n_m: float
    tire_damping_n_s_m: float


def build_quarter_car_params(
    vehicle_cfg: dict[str, Any],
    sprung_mass_kg: float | None = None,
    damping_setting: str = "medium",
) -> QuarterCarParams:
    """Construct quarter-car parameters from YAML vehicle configuration.

    Parameters
    ----------
    vehicle_cfg:
        Vehicle configuration dictionary loaded from YAML.
    sprung_mass_kg:
        Optional sprung mass override [kg]. Defaults to nominal mass from config.
    damping_setting:
        Damping mode key (e.g., 'soft', 'medium', 'firm').

    Returns
    -------
    QuarterCarParams
        Validated parameter dataclass for simulation.
    """
    damping_map: dict[str, float] = vehicle_cfg["damping_settings"]
    if damping_setting not in damping_map:
        raise ValueError(
            f"Unknown damping setting '{damping_setting}'. Expected one of {list(damping_map.keys())}."
        )

    mass_s = (
        float(vehicle_cfg["sprung_mass_kg"]["nominal"])
        if sprung_mass_kg is None
        else float(sprung_mass_kg)
    )
    return QuarterCarParams(
        sprung_mass_kg=mass_s,
        unsprung_mass_kg=float(vehicle_cfg["unsprung_mass_kg"]),
        suspension_stiffness_n_m=float(vehicle_cfg["suspension_stiffness_n_m"]),
        suspension_damping_n_s_m=float(damping_map[damping_setting]),
        tire_stiffness_n_m=float(vehicle_cfg["tire_stiffness_n_m"]),
        tire_damping_n_s_m=float(vehicle_cfg["tire_damping_n_s_m"]),
    )


def _compute_accelerations(
    zs: np.ndarray | float,
    zs_dot: np.ndarray | float,
    zu: np.ndarray | float,
    zu_dot: np.ndarray | float,
    zr: np.ndarray | float,
    zr_dot: np.ndarray | float,
    params: QuarterCarParams,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Compute sprung (body) and unsprung (wheel) vertical accelerations."""
    f_susp = -params.suspension_stiffness_n_m * (zs - zu) - params.suspension_damping_n_s_m * (
        zs_dot - zu_dot
    )
    f_tire = -params.tire_stiffness_n_m * (zu - zr) - params.tire_damping_n_s_m * (zu_dot - zr_dot)

    zs_ddot = f_susp / params.sprung_mass_kg
    zu_ddot = (-f_susp + f_tire) / params.unsprung_mass_kg
    return zs_ddot, zu_ddot


def simulate_quarter_car(
    t_eval: np.ndarray,
    z_r: np.ndarray,
    z_r_dot: np.ndarray,
    params: QuarterCarParams,
    solver_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Simulate a 2-DOF quarter-car over a prescribed road profile.

    Parameters
    ----------
    t_eval:
        Uniformly spaced evaluation time vector [s], shape (N,).
    z_r:
        Road vertical elevation [m] at ``t_eval``, shape (N,).
    z_r_dot:
        Road vertical velocity [m/s] at ``t_eval``, shape (N,).
    params:
        Quarter-car physical parameters.
    solver_cfg:
        ODE solver configuration dictionary (method, rtol, atol).

    Returns
    -------
    pd.DataFrame
        Time-series DataFrame with columns ``time_s``, ``road_elevation_m``,
        ``body_acc_m_s2``, ``wheel_acc_m_s2``, and ``suspension_travel_m``.
    """
    if not (t_eval.shape == z_r.shape == z_r_dot.shape):
        raise ValueError(
            f"Shape mismatch: t_eval={t_eval.shape}, z_r={z_r.shape}, z_r_dot={z_r_dot.shape}."
        )

    dt = float(t_eval[1] - t_eval[0])
    t0 = float(t_eval[0])
    n_pts = len(t_eval)

    def ode_rhs(t: float, y: np.ndarray) -> list[float]:
        zs, zs_dot, zu, zu_dot = float(y[0]), float(y[1]), float(y[2]), float(y[3])
        pos = (t - t0) / dt
        if pos <= 0.0:
            zr_t, zr_dot_t = float(z_r[0]), float(z_r_dot[0])
        elif pos >= n_pts - 1:
            zr_t, zr_dot_t = float(z_r[-1]), float(z_r_dot[-1])
        else:
            i = int(pos)
            frac = pos - i
            zr_t = float(z_r[i] + frac * (z_r[i + 1] - z_r[i]))
            zr_dot_t = float(z_r_dot[i] + frac * (z_r_dot[i + 1] - z_r_dot[i]))
        zs_ddot, zu_ddot = _compute_accelerations(zs, zs_dot, zu, zu_dot, zr_t, zr_dot_t, params)
        return [zs_dot, float(zs_ddot), zu_dot, float(zu_ddot)]

    sol = solve_ivp(
        ode_rhs,
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=[0.0, 0.0, 0.0, 0.0],
        t_eval=t_eval,
        method=str(solver_cfg["method"]),
        rtol=float(solver_cfg["rtol"]),
        atol=float(solver_cfg["atol"]),
    )
    if not sol.success:
        raise RuntimeError(f"Quarter-car ODE integration failed: {sol.message}")

    zs, zs_dot, zu, zu_dot = sol.y
    body_acc, wheel_acc = _compute_accelerations(zs, zs_dot, zu, zu_dot, z_r, z_r_dot, params)
    suspension_travel = zs - zu

    return pd.DataFrame(
        {
            "time_s": t_eval,
            "road_elevation_m": z_r,
            "body_acc_m_s2": body_acc,
            "wheel_acc_m_s2": wheel_acc,
            "suspension_travel_m": suspension_travel,
        }
    )

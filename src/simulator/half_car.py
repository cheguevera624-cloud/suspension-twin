"""4-DOF half-car suspension model with nonlinear elements and skyhook control."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class HalfCarParams:
    """Physical and nonlinear parameters for a 4-DOF half-car model."""

    sprung_mass_kg: float = 600.0
    pitch_inertia_kg_m2: float = 900.0
    unsprung_mass_front_kg: float = 40.0
    unsprung_mass_rear_kg: float = 40.0
    cg_to_front_m: float = 1.15
    cg_to_rear_m: float = 1.15
    suspension_stiffness_n_m: float = 22000.0
    suspension_damping_n_s_m: float = 1800.0
    tire_stiffness_n_m: float = 200000.0
    tire_damping_n_s_m: float = 100.0
    # Nonlinear elements
    progressive_beta: float = 80.0
    bump_stop_clearance_m: float = 0.065
    bump_stop_stiffness_n_m: float = 120000.0
    compression_ratio: float = 0.75
    rebound_ratio: float = 1.25
    # Skyhook semi-active control
    skyhook_enabled: bool = False
    skyhook_damping_n_s_m: float = 3500.0
    skyhook_min_passive_n_s_m: float = 400.0


def build_half_car_params(
    vehicle_cfg: dict[str, Any],
    sprung_mass_kg: float | None = None,
    damping_setting: str = "medium",
    nonlinear: bool = True,
    skyhook: bool = False,
) -> HalfCarParams:
    """Construct half-car parameters from YAML vehicle configuration."""
    qc_mass = (
        float(vehicle_cfg["sprung_mass_kg"]["nominal"])
        if sprung_mass_kg is None
        else float(sprung_mass_kg)
    )
    return HalfCarParams(
        sprung_mass_kg=2.0 * qc_mass,
        pitch_inertia_kg_m2=900.0,
        unsprung_mass_front_kg=float(vehicle_cfg["unsprung_mass_kg"]),
        unsprung_mass_rear_kg=float(vehicle_cfg["unsprung_mass_kg"]),
        cg_to_front_m=1.15,
        cg_to_rear_m=1.15,
        suspension_stiffness_n_m=float(vehicle_cfg["suspension_stiffness_n_m"]),
        suspension_damping_n_s_m=float(vehicle_cfg["damping_settings"][damping_setting]),
        tire_stiffness_n_m=float(vehicle_cfg["tire_stiffness_n_m"]),
        tire_damping_n_s_m=float(vehicle_cfg["tire_damping_n_s_m"]),
        progressive_beta=80.0 if nonlinear else 0.0,
        bump_stop_clearance_m=0.065,
        bump_stop_stiffness_n_m=120000.0 if nonlinear else 0.0,
        compression_ratio=0.75 if nonlinear else 1.0,
        rebound_ratio=1.25 if nonlinear else 1.0,
        skyhook_enabled=skyhook,
    )


def delay_road_for_rear_axle(
    t_eval: np.ndarray,
    z_r_front: np.ndarray,
    z_r_dot_front: np.ndarray,
    wheelbase_m: float,
    speed_kmh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Delay front-axle road profile by ``wheelbase / speed`` for the rear axle."""
    speed_ms = max(float(speed_kmh) / 3.6, 1e-3)
    delay_s = float(wheelbase_m) / speed_ms
    t_delayed = t_eval - delay_s
    z_r_rear = np.interp(t_delayed, t_eval, z_r_front, left=float(z_r_front[0]))
    z_r_dot_rear = np.interp(t_delayed, t_eval, z_r_dot_front, left=0.0)
    return z_r_rear, z_r_dot_rear


def _corner_suspension_force(
    d: float,
    d_dot: float,
    z_corner_dot: float,
    p: HalfCarParams,
) -> float:
    """Compute upward suspension force on body corner with progressive spring, bump stop, asymmetric damper, and skyhook."""
    # Progressive spring
    f_spring = -p.suspension_stiffness_n_m * d * (1.0 + p.progressive_beta * (d**2))

    # Elastic bump stop
    f_bump = 0.0
    if p.bump_stop_stiffness_n_m > 0.0 and abs(d) > p.bump_stop_clearance_m:
        f_bump = -p.bump_stop_stiffness_n_m * np.sign(d) * (abs(d) - p.bump_stop_clearance_m)

    # Asymmetric passive or skyhook semi-active damper
    if p.skyhook_enabled:
        blend = 0.5 * (1.0 + np.tanh((z_corner_dot * d_dot) / 1e-4))
        f_damp = -(
            blend * p.skyhook_damping_n_s_m * z_corner_dot
            + (1.0 - blend) * p.skyhook_min_passive_n_s_m * d_dot
        )
    else:
        c_eff = p.suspension_damping_n_s_m * (
            p.compression_ratio if d_dot < 0.0 else p.rebound_ratio
        )
        f_damp = -c_eff * d_dot

    return float(f_spring + f_bump + f_damp)


def simulate_half_car(
    t_eval: np.ndarray,
    z_r_front: np.ndarray,
    z_r_dot_front: np.ndarray,
    speed_kmh: float,
    params: HalfCarParams,
    solver_cfg: dict[str, Any],
    symmetric_road: bool = False,
) -> pd.DataFrame:
    """Simulate 4-DOF half-car (heave, pitch, front wheel, rear wheel) with ``solve_ivp``."""
    wheelbase = params.cg_to_front_m + params.cg_to_rear_m
    if symmetric_road:
        z_r_rear, z_r_dot_rear = z_r_front, z_r_dot_front
    else:
        z_r_rear, z_r_dot_rear = delay_road_for_rear_axle(
            t_eval, z_r_front, z_r_dot_front, wheelbase, speed_kmh
        )

    dt = float(t_eval[1] - t_eval[0])
    t0 = float(t_eval[0])
    n_pts = len(t_eval)

    def _interp(arr: np.ndarray, t: float) -> float:
        pos = (t - t0) / dt
        if pos <= 0.0:
            return float(arr[0])
        if pos >= n_pts - 1:
            return float(arr[-1])
        i = int(pos)
        frac = pos - i
        return float(arr[i] + frac * (arr[i + 1] - arr[i]))

    def ode_rhs(t: float, y: np.ndarray) -> list[float]:
        zs, zs_dot, th, th_dot, zuf, zuf_dot, zur, zur_dot = [float(v) for v in y]

        zrf = _interp(z_r_front, t)
        zrdf = _interp(z_r_dot_front, t)
        zrr = _interp(z_r_rear, t)
        zrdr = _interp(z_r_dot_rear, t)

        zsf = zs + params.cg_to_front_m * th
        zsf_dot = zs_dot + params.cg_to_front_m * th_dot
        zsr = zs - params.cg_to_rear_m * th
        zsr_dot = zs_dot - params.cg_to_rear_m * th_dot

        ff = _corner_suspension_force(zsf - zuf, zsf_dot - zuf_dot, zsf_dot, params)
        fr = _corner_suspension_force(zsr - zur, zsr_dot - zur_dot, zsr_dot, params)

        ftf = -params.tire_stiffness_n_m * (zuf - zrf) - params.tire_damping_n_s_m * (zuf_dot - zrdf)
        ftr = -params.tire_stiffness_n_m * (zur - zrr) - params.tire_damping_n_s_m * (zur_dot - zrdr)

        zs_ddot = (ff + fr) / params.sprung_mass_kg
        th_ddot = (params.cg_to_front_m * ff - params.cg_to_rear_m * fr) / params.pitch_inertia_kg_m2
        zuf_ddot = (-ff + ftf) / params.unsprung_mass_front_kg
        zur_ddot = (-fr + ftr) / params.unsprung_mass_rear_kg
        return [zs_dot, zs_ddot, th_dot, th_ddot, zuf_dot, zuf_ddot, zur_dot, zur_ddot]

    sol = solve_ivp(
        ode_rhs,
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=[0.0] * 8,
        t_eval=t_eval,
        method=str(solver_cfg["method"]),
        rtol=float(solver_cfg["rtol"]),
        atol=float(solver_cfg["atol"]),
    )
    if not sol.success:
        raise RuntimeError(f"Half-car ODE integration failed: {sol.message}")

    zs, zs_dot, th, th_dot, zuf, zuf_dot, zur, zur_dot = sol.y
    body_acc = np.zeros(n_pts, dtype=float)
    for k in range(n_pts):
        zsf = zs[k] + params.cg_to_front_m * th[k]
        zsf_dot = zs_dot[k] + params.cg_to_front_m * th_dot[k]
        zsr = zs[k] - params.cg_to_rear_m * th[k]
        zsr_dot = zs_dot[k] - params.cg_to_rear_m * th_dot[k]
        ff = _corner_suspension_force(zsf - zuf[k], zsf_dot - zuf_dot[k], zsf_dot, params)
        fr = _corner_suspension_force(zsr - zur[k], zsr_dot - zur_dot[k], zsr_dot, params)
        body_acc[k] = (ff + fr) / params.sprung_mass_kg

    return pd.DataFrame(
        {
            "time_s": t_eval,
            "z_s": zs,
            "theta_rad": th,
            "z_uf": zuf,
            "z_ur": zur,
            "body_acc_m_s2": body_acc,
            "front_susp_travel_m": (zs + params.cg_to_front_m * th) - zuf,
            "rear_susp_travel_m": (zs - params.cg_to_rear_m * th) - zur,
        }
    )

"""Unit tests for Python and TypeScript 4-DOF half-car models vs quarter-car limit."""

import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

from src.comfort.iso2631 import load_comfort_config, weighted_rms
from src.simulator.half_car import build_half_car_params, simulate_half_car
from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car
from src.simulator.road import generate_iso8608_profile


def test_half_car_reduces_to_quarter_car_in_symmetric_linear_limit(tmp_path: Path) -> None:
    """With symmetric road and linear settings, half-car pitch=0 and heave=quarter-car."""
    with Path("configs/scenarios.yaml").open("r", encoding="utf-8") as f:
        scen_cfg = yaml.safe_load(f)

    t = np.arange(0.0, 3.0, 1.0 / 1000.0)
    z_r, z_r_dot = generate_iso8608_profile(t, "C", 60.0, scen_cfg["road"], seed=42)

    qc_params = build_quarter_car_params(
        scen_cfg["vehicle"], sprung_mass_kg=300.0, damping_setting="medium"
    )
    qc_df = simulate_quarter_car(t, z_r, z_r_dot, qc_params, scen_cfg["simulation"]["solver"])

    hc_params = build_half_car_params(
        scen_cfg["vehicle"],
        sprung_mass_kg=300.0,
        damping_setting="medium",
        nonlinear=False,
        skyhook=False,
    )
    hc_df = simulate_half_car(
        t,
        z_r,
        z_r_dot,
        speed_kmh=60.0,
        params=hc_params,
        solver_cfg=scen_cfg["simulation"]["solver"],
        symmetric_road=True,
    )

    # Zero pitch and close match to quarter-car body acceleration & travel
    assert np.allclose(hc_df["theta_rad"], 0.0, atol=1e-8)
    assert np.allclose(hc_df["body_acc_m_s2"], qc_df["body_acc_m_s2"], rtol=1e-3, atol=5e-4)
    assert np.allclose(hc_df["front_susp_travel_m"], qc_df["suspension_travel_m"], rtol=1e-3, atol=1e-5)

    # Also verify TypeScript halfCar.ts matches in the symmetric linear limit
    in_json = tmp_path / "hc_in.json"
    in_json.write_text(
        json.dumps({"timeS": t.tolist(), "zR": z_r.tolist(), "zRDot": z_r_dot.tolist()}),
        encoding="utf-8",
    )
    sim_dir = Path("web/src/sim").resolve().as_uri()
    runner = tmp_path / "run_hc.mjs"
    runner.write_text(
        f"""
import fs from "node:fs";
import {{ buildHalfCarParams, simulateHalfCarRK4 }} from "{sim_dir}/halfCar.ts";
const d = JSON.parse(fs.readFileSync({json.dumps(str(in_json))}, "utf-8"));
const p = buildHalfCarParams(300.0, "medium", false, false);
const res = simulateHalfCarRK4(d.timeS, d.zR, d.zRDot, 60.0, p, true);
const maxTheta = Math.max(...Array.from(res.thetaRad, Math.abs));
const rms = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
console.log(JSON.stringify({{ maxTheta, bodyRms: rms(res.bodyAccMs2) }}));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)
    ts_res = json.loads(proc.stdout.strip())
    py_body_rms = float(np.sqrt(np.mean(qc_df["body_acc_m_s2"].to_numpy() ** 2)))
    assert ts_res["maxTheta"] < 1e-6
    assert abs(ts_res["bodyRms"] - py_body_rms) / py_body_rms < 0.02


def test_half_car_delayed_rear_axle_creates_pitch_and_skyhook_improves_comfort() -> None:
    """Delayed rear axle induces pitch, and skyhook reduces aw vs passive."""
    with Path("configs/scenarios.yaml").open("r", encoding="utf-8") as f:
        scen_cfg = yaml.safe_load(f)
    comfort_cfg = load_comfort_config("configs/comfort.yaml")

    t = np.arange(0.0, 5.0, 1.0 / 1000.0)
    z_r, z_r_dot = generate_iso8608_profile(t, "D", 60.0, scen_cfg["road"], seed=42)

    passive_p = build_half_car_params(
        scen_cfg["vehicle"], 300.0, "medium", nonlinear=True, skyhook=False
    )
    sky_p = build_half_car_params(
        scen_cfg["vehicle"], 300.0, "medium", nonlinear=True, skyhook=True
    )

    df_passive = simulate_half_car(t, z_r, z_r_dot, 60.0, passive_p, scen_cfg["simulation"]["solver"])
    df_sky = simulate_half_car(t, z_r, z_r_dot, 60.0, sky_p, scen_cfg["simulation"]["solver"])

    assert np.max(np.abs(df_passive["theta_rad"])) > 1e-3
    aw_passive = weighted_rms(df_passive["body_acc_m_s2"].to_numpy(), 1000.0, comfort_cfg["wk_filter"])
    aw_sky = weighted_rms(df_sky["body_acc_m_s2"].to_numpy(), 1000.0, comfort_cfg["wk_filter"])
    assert aw_sky < aw_passive

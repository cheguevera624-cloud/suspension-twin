"""Unit test comparing TypeScript quarter-car RK4 + Wk port against Python reference."""

import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

from src.comfort.iso2631 import load_comfort_config, weighted_rms
from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car
from src.simulator.road import generate_iso8608_profile


def test_ts_quarter_car_and_wk_matches_python_within_2_percent(tmp_path: Path) -> None:
    """Compare TS RK4 + ISO 2631 Wk against Python on the exact same road input."""
    with Path("configs/scenarios.yaml").open("r", encoding="utf-8") as f:
        scen_cfg = yaml.safe_load(f)
    comfort_cfg = load_comfort_config("configs/comfort.yaml")

    fs = 1000
    t = np.arange(0.0, 5.0, 1.0 / fs)
    z_r, z_r_dot = generate_iso8608_profile(t, "C", 60.0, scen_cfg["road"], seed=42)

    params = build_quarter_car_params(
        scen_cfg["vehicle"], sprung_mass_kg=300.0, damping_setting="medium"
    )
    py_df = simulate_quarter_car(t, z_r, z_r_dot, params, scen_cfg["simulation"]["solver"])
    py_aw = weighted_rms(py_df["body_acc_m_s2"].to_numpy(), float(fs), comfort_cfg["wk_filter"])
    py_body_rms = float(np.sqrt(np.mean(py_df["body_acc_m_s2"].to_numpy() ** 2)))
    py_susp_rms = float(np.sqrt(np.mean(py_df["suspension_travel_m"].to_numpy() ** 2)))

    input_json = tmp_path / "road_input.json"
    input_json.write_text(
        json.dumps({"timeS": t.tolist(), "zR": z_r.tolist(), "zRDot": z_r_dot.tolist()}),
        encoding="utf-8",
    )

    runner_ts = tmp_path / "run_ts.mjs"
    sim_dir = Path("web/src/sim").resolve().as_uri()
    runner_ts.write_text(
        f"""
import fs from "node:fs";
import {{ buildQuarterCarParams, simulateQuarterCarRK4 }} from "{sim_dir}/quarterCar.ts";
import {{ weightedRms }} from "{sim_dir}/iso2631.ts";

const data = JSON.parse(fs.readFileSync({json.dumps(str(input_json))}, "utf-8"));
const params = buildQuarterCarParams(300.0, "medium");
const res = simulateQuarterCarRK4(data.timeS, data.zR, data.zRDot, params);
const aw = weightedRms(res.bodyAccMs2, 1000.0);
const rms = (arr) => Math.sqrt(arr.reduce((s, v) => s + v * v, 0) / arr.length);
console.log(JSON.stringify({{
  aw,
  bodyRms: rms(res.bodyAccMs2),
  suspRms: rms(res.suspensionTravelM)
}}));
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        ["node", str(runner_ts)],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_res = json.loads(proc.stdout.strip())

    assert abs(ts_res["aw"] - py_aw) / py_aw < 0.02
    assert abs(ts_res["bodyRms"] - py_body_rms) / py_body_rms < 0.02
    assert abs(ts_res["suspRms"] - py_susp_rms) / py_susp_rms < 0.02

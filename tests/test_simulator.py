"""Unit tests for the quarter-car simulator, road generator, and Sobol scenarios."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car
from src.simulator.road import generate_iso8608_profile
from src.simulator.scenarios import generate_scenario_table, load_config, run_scenarios

CONFIG_PATH = Path("configs/scenarios.yaml")


def test_iso8608_road_profile_shape_and_roughness() -> None:
    """Verify road profile shape, no NaNs, reproducibility, and class ordering."""
    cfg = load_config(CONFIG_PATH)
    t = np.arange(0.0, 2.0, 1.0 / float(cfg["simulation"]["sample_rate_hz"]))

    z_a1, zd_a1 = generate_iso8608_profile(t, "A", 60.0, cfg["road"], seed=int(cfg["seed"]))
    z_a2, _ = generate_iso8608_profile(t, "A", 60.0, cfg["road"], seed=int(cfg["seed"]))
    z_e, _ = generate_iso8608_profile(t, "E", 60.0, cfg["road"], seed=int(cfg["seed"]))

    assert z_a1.shape == t.shape
    assert zd_a1.shape == t.shape
    assert not np.isnan(z_a1).any()
    assert not np.isnan(zd_a1).any()
    assert np.allclose(z_a1, z_a2)
    assert np.std(z_e) > np.std(z_a1)


def test_quarter_car_outputs_shape_and_no_nans() -> None:
    """Verify simulated outputs have expected 1000 Hz shape, columns, and no NaNs."""
    cfg = load_config(CONFIG_PATH)
    fs = int(cfg["simulation"]["sample_rate_hz"])
    t = np.arange(0.0, 2.0, 1.0 / fs)
    z_r, z_r_dot = generate_iso8608_profile(t, "C", 50.0, cfg["road"], seed=int(cfg["seed"]))

    params = build_quarter_car_params(cfg["vehicle"], damping_setting="medium")
    df = simulate_quarter_car(t, z_r, z_r_dot, params, cfg["simulation"]["solver"])

    expected_cols = [
        "time_s",
        "road_elevation_m",
        "body_acc_m_s2",
        "wheel_acc_m_s2",
        "suspension_travel_m",
    ]
    assert list(df.columns) == expected_cols
    assert df.shape == (2 * fs, len(expected_cols))
    assert not df.isna().any().any()


def test_quarter_car_flat_road_near_zero_acceleration() -> None:
    """Verify that a flat road produces near-zero accelerations and travel."""
    cfg = load_config(CONFIG_PATH)
    t = np.arange(0.0, 2.0, 1.0 / float(cfg["simulation"]["sample_rate_hz"]))
    z_r = np.zeros_like(t)
    z_r_dot = np.zeros_like(t)

    params = build_quarter_car_params(cfg["vehicle"], damping_setting="medium")
    df = simulate_quarter_car(t, z_r, z_r_dot, params, cfg["simulation"]["solver"])

    assert np.allclose(df["body_acc_m_s2"], 0.0, atol=1e-9)
    assert np.allclose(df["wheel_acc_m_s2"], 0.0, atol=1e-9)
    assert np.allclose(df["suspension_travel_m"], 0.0, atol=1e-9)


def test_sobol_scenario_table_bounds_and_count() -> None:
    """Verify Sobol sampling produces >= 200 scenarios within configured bounds."""
    cfg = load_config(CONFIG_PATH)
    df = generate_scenario_table(cfg)

    assert len(df) >= 200
    assert df["road_class"].isin(cfg["scenarios"]["road_classes"]).all()
    assert df["damping_setting"].isin(cfg["scenarios"]["damping_options"]).all()
    assert df["speed_kmh"].between(
        cfg["scenarios"]["speed_kmh"]["min"],
        cfg["scenarios"]["speed_kmh"]["max"],
    ).all()
    assert df["sprung_mass_kg"].between(
        cfg["vehicle"]["sprung_mass_kg"]["min"],
        cfg["vehicle"]["sprung_mass_kg"]["max"],
    ).all()


def test_run_scenarios_saves_parquet_and_metadata(tmp_path: Path) -> None:
    """Verify batch runner writes scenario parquet files and metadata CSV."""
    cfg = load_config(CONFIG_PATH)
    cfg["simulation"]["duration_s"] = 0.2
    cfg["scenarios"]["num_scenarios"] = 4
    temp_cfg_path = tmp_path / "scenarios.yaml"
    temp_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "raw"
    meta = run_scenarios(config_path=temp_cfg_path, output_dir=out_dir)

    assert len(meta) == 4
    meta_csv = out_dir / str(cfg["scenarios"]["metadata_filename"])
    assert meta_csv.exists()

    for path_str in meta["parquet_path"]:
        pq_path = Path(path_str)
        assert pq_path.exists()
        df = pd.read_parquet(pq_path)
        assert len(df) == 200
        assert not df.isna().any().any()

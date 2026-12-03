"""Unit tests for Phase 5 windowed dataset, twin baseline, and comfort models."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.comfort_model import run_group_cv, run_stress_split
from src.models.dataset import compute_band_powers, load_models_config
from src.models.twin_baseline import simulate_twin_from_fused_road

MODELS_CFG_PATH = Path("configs/models.yaml")


def test_no_clean_targets_in_feature_columns() -> None:
    """Verify clean ground-truth targets are never listed as model features."""
    cfg = load_models_config(MODELS_CFG_PATH)
    all_feats = set(cfg["features"]["numeric_columns"]) | set(cfg["features"]["categorical_columns"])
    forbidden = {"aw_true", "vdv_true", "crest_true", "mtvv_true", "body_acc_m_s2"}
    assert all_feats.isdisjoint(forbidden)


def test_band_powers_and_dataset_no_nans() -> None:
    """Verify band power helper and saved window dataset contain no NaNs."""
    cfg = load_models_config(MODELS_CFG_PATH)
    t = np.arange(0.0, 5.0, 1.0 / 200.0)
    sig = np.sin(2.0 * np.pi * 3.0 * t) + 0.5 * np.cos(2.0 * np.pi * 8.0 * t)
    powers = compute_band_powers(sig, fs=200.0, bands_hz=cfg["features"]["band_power_hz"])
    assert len(powers) == 4
    assert all(np.isfinite(v) and v >= 0.0 for v in powers.values())

    ds_path = Path(cfg["paths"]["dataset_path"])
    if ds_path.exists():
        df = pd.read_parquet(ds_path)
        num_cols = list(cfg["features"]["numeric_columns"])
        assert not df[["aw_true", "vdv_true", "aw_twin", *num_cols]].isna().any().any()


def test_twin_baseline_deterministic() -> None:
    """Verify nominal quarter-car twin simulation is deterministic for identical input."""
    cfg = load_models_config(MODELS_CFG_PATH)
    with Path(cfg["paths"]["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)

    t = np.arange(0.0, 1.0, 1.0 / 200.0)
    fused_df = pd.DataFrame({"time_s": t, "z_r": 0.01 * np.sin(2.0 * np.pi * 2.0 * t)})

    out1 = simulate_twin_from_fused_road(fused_df, scenarios_cfg)
    out2 = simulate_twin_from_fused_road(fused_df, scenarios_cfg)
    assert np.allclose(out1["body_acc_m_s2"], out2["body_acc_m_s2"])


def test_no_scenario_leakage_in_cv_and_stress_split() -> None:
    """Verify GroupKFold and stress split have zero scenario_id overlap."""
    cfg = load_models_config(MODELS_CFG_PATH)
    ds_path = Path(cfg["paths"]["dataset_path"])
    assert ds_path.exists(), "Run dataset and twin_baseline before testing CV splits."

    df = pd.read_parquet(ds_path)
    oof_df, cv_summary, _ = run_group_cv(df, cfg)
    stress_df, stress_summary = run_stress_split(df, cfg)

    assert len(oof_df) == len(df)
    assert oof_df["fold"].nunique() == int(cfg["cv"]["n_splits"])
    # Each scenario_id must appear in exactly one fold
    assert (oof_df.groupby("scenario_id")["fold"].nunique() == 1).all()

    assert len(stress_df) > 0
    cv_by_model = {r["model"]: r for r in cv_summary}
    stress_by_model = {r["model"]: r for r in stress_summary}
    assert cv_by_model["hybrid"]["r2"] > 0.90
    assert stress_by_model["hybrid"]["mae"] < stress_by_model["baseline"]["mae"]

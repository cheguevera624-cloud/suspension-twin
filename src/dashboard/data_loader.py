"""Cached data and configuration loaders for the Streamlit dashboard."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yaml

from src.models.twin_baseline import simulate_twin_from_fused_road


@st.cache_data
def load_dashboard_config(config_path: str = "configs/dashboard.yaml") -> dict[str, Any]:
    """Load dashboard YAML configuration."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_sub_configs(paths: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Load scenarios, sensors, comfort, and models YAML configurations."""
    out: dict[str, dict[str, Any]] = {}
    for key in ("scenarios_config", "sensors_config", "comfort_config", "models_config"):
        with Path(paths[key]).open("r", encoding="utf-8") as f:
            out[key] = yaml.safe_load(f)
    return out


@st.cache_data
def load_overview_tables(paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Load scenario-level comfort, fusion summary, and raw metadata tables."""
    return {
        "comfort": pd.read_parquet(paths["comfort_table"]),
        "fusion": pd.read_csv(paths["fusion_summary"]),
        "raw_meta": pd.read_csv(paths["raw_metadata"]),
    }


@st.cache_data
def load_model_artifacts(paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Load saved Phase 5 & Phase 6 model predictions, uncertainty, and summary tables."""
    return {
        "window_dataset": pd.read_parquet(paths["window_dataset"]),
        "oof_predictions": pd.read_parquet(paths["oof_predictions"]),
        "oof_uncertainty": pd.read_parquet(paths["oof_uncertainty"]),
        "stress_uncertainty": pd.read_parquet(paths["stress_uncertainty"]),
        "metrics_summary": pd.read_csv(paths["metrics_summary"]),
        "phase6_summary": pd.read_csv(paths["phase6_summary"]),
        "recommender": pd.read_parquet(paths["recommender_results"]),
        "ablation_summary": pd.read_csv(paths["ablation_summary"]),
    }


@st.cache_data
def load_scenario_signals(scenario_id: str, paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Load clean, measured, processed, and fused time-series for one scenario."""
    return {
        "raw": pd.read_parquet(Path(paths["raw_dir"]) / f"{scenario_id}.parquet"),
        "meas_body": pd.read_parquet(Path(paths["measured_dir"]) / f"{scenario_id}_body_acc.parquet"),
        "meas_susp": pd.read_parquet(
            Path(paths["measured_dir"]) / f"{scenario_id}_suspension_travel.parquet"
        ),
        "processed": pd.read_parquet(Path(paths["processed_dir"]) / f"{scenario_id}.parquet"),
        "fused": pd.read_parquet(Path(paths["fused_dir"]) / f"{scenario_id}.parquet"),
    }


@st.cache_data
def load_scenario_twin_response(
    scenario_id: str,
    paths: dict[str, str],
) -> pd.DataFrame:
    """Compute cached nominal quarter-car twin response driven by fused road estimate."""
    fused_df = pd.read_parquet(Path(paths["fused_dir"]) / f"{scenario_id}.parquet")
    with Path(paths["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)
    return simulate_twin_from_fused_road(fused_df, scenarios_cfg)

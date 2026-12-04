"""Smoke tests for Phase 7 Streamlit dashboard modules and data loaders."""

from src.dashboard import app as dashboard_app
from src.dashboard.data_loader import (
    load_dashboard_config,
    load_model_artifacts,
    load_overview_tables,
    load_scenario_signals,
    load_scenario_twin_response,
    load_sub_configs,
)


def test_dashboard_imports_and_loads_all_page_data() -> None:
    """Verify dashboard modules import cleanly and all page datasets load without errors."""
    assert callable(dashboard_app.main)
    assert "Supported" in dashboard_app.support_badge_html(True)
    assert "Unsupported" in dashboard_app.support_badge_html(False)

    cfg = load_dashboard_config("configs/dashboard.yaml")
    assert len(cfg["pages"]) == 7

    paths = cfg["paths"]
    sub_cfgs = load_sub_configs(paths)
    assert "sensors_config" in sub_cfgs

    ov = load_overview_tables(paths)
    assert len(ov["comfort"]) >= 256
    assert len(ov["fusion"]) >= 256

    art = load_model_artifacts(paths)
    assert len(art["oof_uncertainty"]) >= 2304
    assert len(art["stress_uncertainty"]) > 0
    assert len(art["recommender"]) == 50
    assert len(art["ablation_summary"]) == 4

    sigs = load_scenario_signals("scenario_0000", paths)
    assert set(sigs.keys()) == {"raw", "meas_body", "meas_susp", "processed", "fused"}

    twin_df = load_scenario_twin_response("scenario_0000", paths)
    assert "body_acc_m_s2" in twin_df.columns
    assert len(twin_df) == len(sigs["fused"])

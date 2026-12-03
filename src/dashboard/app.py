"""Multi-page Streamlit dashboard for the Suspension Digital Twin."""

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.comfort.iso2631 import comfort_class
from src.dashboard.data_loader import (
    load_dashboard_config,
    load_model_artifacts,
    load_overview_tables,
    load_scenario_signals,
    load_scenario_twin_response,
    load_sub_configs,
)


def support_badge_html(supported: bool) -> str:
    """Return an HTML green Supported or red Unsupported badge."""
    if supported:
        return (
            '<span style="background-color:#16a34a;color:white;padding:3px 10px;'
            'border-radius:12px;font-weight:600;font-size:0.85rem;">Supported</span>'
        )
    return (
        '<span style="background-color:#dc2626;color:white;padding:3px 10px;'
        'border-radius:12px;font-weight:600;font-size:0.85rem;">Unsupported</span>'
    )


def _shade_boolean_regions(
    fig: go.Figure,
    t: np.ndarray,
    flag: np.ndarray,
    color: str,
    row: int,
) -> None:
    """Add shaded vertical rectangles for contiguous True regions."""
    if not flag.any():
        return
    padded = np.concatenate([[False], flag, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    for s, e in zip(starts, ends):
        fig.add_vrect(
            x0=float(t[s]),
            x1=float(t[e]),
            fillcolor=color,
            opacity=0.2,
            line_width=0,
            row=row,
            col=1,
        )


def render_overview(
    comfort_df: pd.DataFrame,
    fusion_df: pd.DataFrame,
    sub_cfgs: dict[str, dict[str, Any]],
    max_rows: int,
) -> None:
    """Render Page 1: Overview."""
    st.header("1. System Overview")
    st.markdown(
        """
        **Pipeline Architecture:**
        `Simulated Sensors (6 channels)` → `Cross-Correlation Sync & Filtering` →
        `5-State Kalman Filter + RTS Smoother (OU Road)` → `2-DOF Quarter-Car Twin` →
        `Hybrid Residual LightGBM + 1D-CNN Ensemble` → `Split Conformal Intervals & OOD Gate` →
        `UCB Damping Recommender`
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Scenarios", f"{len(comfort_df)}")
    c2.metric("Mean aw_true [m/s²]", f"{comfort_df['aw_true'].mean():.3f}")
    c3.metric("Mean VDV_true [m/s^1.75]", f"{comfort_df['vdv_true'].mean():.3f}")
    c4.metric("Mean NIS in 95% Bounds", f"{fusion_df['pct_nis_in_bounds'].mean():.1f}%")

    st.subheader("Sensor Configuration")
    sensors_cfg = sub_cfgs["sensors_config"]["sensors"]
    sensor_rows = [
        {
            "Sensor": name,
            "Rate [Hz]": s["sample_rate_hz"],
            "Noise Std": s["noise_std"],
            "Bias": s["bias"],
            "Delay [ms]": s["delay_ms"],
        }
        for name, s in sensors_cfg.items()
    ]
    st.dataframe(pd.DataFrame(sensor_rows), use_container_width=True, hide_index=True)

    st.subheader("Key Assumptions & ISO 2631-1 Metrics")
    st.markdown(
        "- **ISO 2631-1 $W_k$ Weighting:** Vertical whole-body vibration weighting (band-limiting + a-v transition + upward step) yielding $a_w$ [m/s²] and VDV [m/s¹·⁷⁵].\n"
        "- **Road Estimation:** Ornstein-Uhlenbeck (mean-reverting) road state makes all 5 states observable (rank 5/5) while eliminating DC drift.\n"
        "- **Strict Grouping:** All overlapping 2 s windows from the same `scenario_id` remain in the same `GroupKFold` fold."
    )

    st.subheader("Filtered Scenarios")
    merged = comfort_df.merge(
        fusion_df[["scenario_id", "mean_nis", "pct_nis_in_bounds", "rmse_road_elevation_m"]],
        on="scenario_id",
        how="left",
    )
    st.dataframe(merged.head(max_rows), use_container_width=True, hide_index=True)


def render_raw_vs_fused(scenario_id: str, paths: dict[str, str]) -> None:
    """Render Page 2: Raw vs Fused signals with +/-2 sigma band and fault shading."""
    st.header(f"2. Raw vs Processed vs Fused — `{scenario_id}`")
    show_true = st.checkbox("Show clean ground-truth signal", value=True)
    sigs = load_scenario_signals(scenario_id, paths)
    raw_df, mb_df, ms_df, proc_df, fused_df = (
        sigs["raw"],
        sigs["meas_body"],
        sigs["meas_susp"],
        sigs["processed"],
        sigs["fused"],
    )

    t_f = fused_df["time_s"].to_numpy()
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Body Acceleration [m/s²]",
            "Suspension Travel [mm]",
            "Road Elevation Estimate [mm] (±2σ band)",
        ),
        vertical_spacing=0.07,
    )

    # Row 1: Body acceleration
    fig.add_trace(
        go.Scatter(x=mb_df["time_s"], y=mb_df["body_acc"], name="Measured", line=dict(color="lightcoral", width=1)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=proc_df["time_s"], y=proc_df["body_acc"], name="Processed", line=dict(color="orange", width=1)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_f, y=fused_df["body_acc_est"], name="Fused", line=dict(color="#1d4ed8", width=1.6)),
        row=1, col=1,
    )
    if show_true:
        fig.add_trace(
            go.Scatter(x=raw_df["time_s"], y=raw_df["body_acc_m_s2"], name="True", line=dict(color="#16a34a", width=1, dash="dot")),
            row=1, col=1,
        )
    _shade_boolean_regions(fig, proc_df["time_s"].to_numpy(), ~proc_df["mask_body_acc"].to_numpy(bool), "gray", 1)
    _shade_boolean_regions(fig, proc_df["time_s"].to_numpy(), proc_df["anomaly_flag_body_acc"].to_numpy(bool), "red", 1)

    # Row 2: Suspension travel
    fig.add_trace(
        go.Scatter(x=ms_df["time_s"], y=ms_df["suspension_travel"] * 1000.0, name="Measured Susp", line=dict(color="lightcoral", width=1), showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_f, y=fused_df["suspension_travel_est"] * 1000.0, name="Fused Susp", line=dict(color="#1d4ed8", width=1.6), showlegend=False),
        row=2, col=1,
    )
    if show_true:
        fig.add_trace(
            go.Scatter(x=raw_df["time_s"], y=raw_df["suspension_travel_m"] * 1000.0, name="True Susp", line=dict(color="#16a34a", width=1, dash="dot"), showlegend=False),
            row=2, col=1,
        )
    _shade_boolean_regions(fig, proc_df["time_s"].to_numpy(), ~proc_df["mask_suspension_travel"].to_numpy(bool), "gray", 2)

    # Row 3: Road elevation + +/- 2 sigma band
    z_r_mm = fused_df["z_r"].to_numpy() * 1000.0
    std_mm = fused_df["std_z_r"].to_numpy() * 1000.0
    fig.add_trace(
        go.Scatter(x=t_f, y=z_r_mm + 2.0 * std_mm, mode="lines", line=dict(width=0), showlegend=False),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_f, y=z_r_mm - 2.0 * std_mm, fill="tonexty", fillcolor="rgba(29,78,216,0.2)",
            mode="lines", line=dict(width=0), name="±2σ band",
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_f, y=z_r_mm, name="Fused Road", line=dict(color="#1d4ed8", width=1.5)),
        row=3, col=1,
    )
    if show_true:
        fig.add_trace(
            go.Scatter(x=raw_df["time_s"], y=raw_df["road_elevation_m"] * 1000.0, name="True Road", line=dict(color="#16a34a", width=1, dash="dot")),
            row=3, col=1,
        )

    fig.update_layout(height=780, margin=dict(t=40, b=20))
    fig.update_xaxes(title_text="Time [s]", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Shaded regions: gray = long dropout (masked), red = detected anomaly.")


def render_simulation(scenario_id: str, paths: dict[str, str]) -> None:
    """Render Page 3: Digital Twin simulation vs fused response and residuals."""
    st.header(f"3. Quarter-Car Digital Twin Simulation — `{scenario_id}`")
    sigs = load_scenario_signals(scenario_id, paths)
    fused_df = sigs["fused"]
    proc_df = sigs["processed"]
    twin_df = load_scenario_twin_response(scenario_id, paths)

    residual = fused_df["body_acc_est"].to_numpy() - twin_df["body_acc_m_s2"].to_numpy()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Body Acceleration: Twin vs Fused vs Processed [m/s²]", "Residual (Fused − Twin) [m/s²]"),
    )
    fig.add_trace(go.Scatter(x=proc_df["time_s"], y=proc_df["body_acc"], name="Processed", line=dict(color="orange", width=1), opacity=0.6), row=1, col=1)
    fig.add_trace(go.Scatter(x=fused_df["time_s"], y=fused_df["body_acc_est"], name="Fused", line=dict(color="#1d4ed8", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=twin_df["time_s"], y=twin_df["body_acc_m_s2"], name="Nominal Twin", line=dict(color="#16a34a", width=1.4, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=fused_df["time_s"], y=residual, name="Residual", line=dict(color="#7c3aed", width=1.2)), row=2, col=1)
    fig.update_layout(height=580)
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


def render_comfort(
    scenario_id: str,
    comfort_df: pd.DataFrame,
    oof_unc_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> None:
    """Render Page 4: Comfort predictions, conformal intervals, and ISO class."""
    st.header(f"4. Ride Comfort & Uncertainty — `{scenario_id}`")
    c_row = comfort_df[comfort_df["scenario_id"] == scenario_id].iloc[0]
    win_df = oof_unc_df[oof_unc_df["scenario_id"] == scenario_id].sort_values("window_idx")

    pred_mean = float(win_df["pred_hybrid"].mean())
    ci_lo_mean = float(win_df["ci_lower"].mean())
    ci_hi_mean = float(win_df["ci_upper"].mean())
    all_supported = bool(win_df["supported"].all())
    iso_pred = comfort_class(pred_mean, thresholds)

    st.markdown(f"**Scenario Support Status:** {support_badge_html(all_supported)}", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("aw_true [m/s²]", f"{c_row['aw_true']:.3f}", c_row["comfort_class_true"])
    c2.metric("Predicted aw [m/s²]", f"{pred_mean:.3f}", f"90% CI [{ci_lo_mean:.2f}, {ci_hi_mean:.2f}]")
    c3.metric("VDV_true vs VDV_fused", f"{c_row['vdv_true']:.2f} vs {c_row['vdv_fused']:.2f}")
    c4.metric("Predicted ISO Class", iso_pred, f"Mean err={abs(c_row['aw_true'] - pred_mean):.3f}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=win_df["window_idx"],
            y=win_df["ci_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=win_df["window_idx"],
            y=win_df["ci_lower"],
            fill="tonexty",
            fillcolor="rgba(29,78,216,0.2)",
            mode="lines",
            line=dict(width=0),
            name="90% Conformal CI",
        )
    )
    fig.add_trace(go.Scatter(x=win_df["window_idx"], y=win_df["pred_hybrid"], mode="lines+markers", name="Predicted aw (Hybrid)", line=dict(color="#1d4ed8")))
    fig.add_trace(go.Scatter(x=win_df["window_idx"], y=win_df["aw_true"], mode="lines+markers", name="aw_true", line=dict(color="#16a34a")))
    fig.update_layout(title="2s Windowed Predictions vs Ground Truth", xaxis_title="Window Index", yaxis_title="aw [m/s²]", height=400)
    st.plotly_chart(fig, use_container_width=True)

    disp = win_df[["window_idx", "aw_true", "pred_hybrid", "ci_lower", "ci_upper", "sigma_aleatoric", "sigma_epistemic", "supported"]].copy()
    disp["abs_error"] = (disp["aw_true"] - disp["pred_hybrid"]).abs()
    st.dataframe(disp, use_container_width=True, hide_index=True)


def render_scenario_comparison(
    oof_unc_df: pd.DataFrame,
    comfort_df: pd.DataFrame,
    speed_bins: list[float],
) -> None:
    """Render Page 5: Heatmaps and box plots across road class, speed, load, damping."""
    st.header("5. Scenario Comparison")
    merged = oof_unc_df.merge(
        comfort_df[["scenario_id", "sprung_mass_kg", "damping_setting"]],
        on="scenario_id",
        how="left",
    )
    merged["abs_error"] = (merged["aw_true"] - merged["pred_hybrid"]).abs()
    merged["speed_bin"] = pd.cut(merged["speed_kmh"], bins=speed_bins).astype(str)

    piv = merged.pivot_table(index="road_class", columns="speed_bin", values="pred_hybrid", aggfunc="mean")
    fig_hm = px.imshow(
        piv,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Mean Predicted aw [m/s²] by Road Class and Speed Bin",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_box1 = px.box(merged, x="road_class", y="abs_error", color="damping_setting", title="Prediction Error by Road Class & Damping")
        st.plotly_chart(fig_box1, use_container_width=True)
    with c2:
        merged["load_bin"] = pd.qcut(merged["sprung_mass_kg"], q=3, labels=["Light", "Medium", "Heavy"]).astype(str)
        fig_box2 = px.box(merged, x="load_bin", y="pred_hybrid", color="road_class", title="Predicted aw by Load Bin & Road Class")
        st.plotly_chart(fig_box2, use_container_width=True)


def render_recommender(scenario_id: str, rec_df: pd.DataFrame) -> None:
    """Render Page 6: Damping recommender."""
    st.header("6. Damping Setting Recommender (Lowest UCB)")
    acc = 100.0 * float(rec_df["correct"].mean())
    st.metric("Recommender Accuracy vs Ground Truth (50 scenarios)", f"{acc:.1f}% ({int(rec_df['correct'].sum())}/{len(rec_df)})")

    sub = rec_df[rec_df["scenario_id"] == scenario_id]
    if len(sub) > 0:
        r = sub.iloc[0]
        st.markdown(
            f"**Selected Scenario `{scenario_id}`:** Recommended **`{r['recommended_damping']}`** "
            f"(True best: **`{r['true_best_damping']}`**) &nbsp; {support_badge_html(bool(r['rec_supported']))}",
            unsafe_allow_html=True,
        )
        bar_df = pd.DataFrame(
            {
                "Damping": ["soft", "medium", "firm"],
                "Ground-Truth aw [m/s²]": [r["aw_true_soft"], r["aw_true_medium"], r["aw_true_firm"]],
            }
        )
        fig = px.bar(
            bar_df,
            x="Damping",
            y="Ground-Truth aw [m/s²]",
            color="Damping",
            title=f"{scenario_id} — Recommended: {r['recommended_damping']} (Pred CI [{r['rec_ci_lower']:.3f}, {r['rec_ci_upper']:.3f}])",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"`{scenario_id}` is outside the 50-scenario recommender benchmark subset; showing full benchmark table below.")

    st.dataframe(rec_df, use_container_width=True, hide_index=True)


def render_validation(
    art: dict[str, pd.DataFrame],
    fusion_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> None:
    """Render Page 7: Validation, Calibration, OOD Histogram, NIS, Unsupported list."""
    st.header("7. Validation, Calibration, OOD & Consistency")
    st.subheader("CV vs Stress-Split Metrics")
    st.dataframe(art["metrics_summary"], use_container_width=True, hide_index=True)
    st.subheader("Uncertainty Coverage, Width & OOD Summary")
    st.dataframe(art["phase6_summary"], use_container_width=True, hide_index=True)
    st.subheader("Ablation Study")
    st.dataframe(art["ablation_summary"], use_container_width=True, hide_index=True)

    oof_u = art["oof_uncertainty"]
    st_u = art["stress_uncertainty"]
    levels = list(cfg["thresholds"]["calibration_levels"])
    cv_obs = [float(oof_u[f"covered_{int(round(l * 100))}"].mean()) for l in levels]
    st_obs = [float(st_u[f"covered_{int(round(l * 100))}"].mean()) for l in levels]

    c1, c2 = st.columns(2)
    with c1:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0.45, 1.0], y=[0.45, 1.0], mode="lines", name="Ideal", line=dict(dash="dash", color="black")))
        fig_cal.add_trace(go.Scatter(x=levels, y=cv_obs, mode="lines+markers", name="5-Fold CV"))
        fig_cal.add_trace(go.Scatter(x=levels, y=st_obs, mode="lines+markers", name="Stress Split"))
        fig_cal.update_layout(title="Conformal Reliability Diagram", xaxis_title="Nominal Coverage", yaxis_title="Observed Coverage")
        st.plotly_chart(fig_cal, use_container_width=True)

    with c2:
        clip_max = float(cfg["thresholds"]["maha_clip_max"])
        fig_ood = go.Figure()
        fig_ood.add_trace(go.Histogram(x=np.clip(oof_u["maha_dist"], 0, clip_max), name="CV Test", opacity=0.6, histnorm="probability density"))
        fig_ood.add_trace(go.Histogram(x=np.clip(st_u["maha_dist"], 0, clip_max), name="Stress Split", opacity=0.6, histnorm="probability density"))
        fig_ood.update_layout(barmode="overlay", title="OOD Mahalanobis Distance: CV vs Stress", xaxis_title="Mahalanobis Distance", yaxis_title="Density")
        st.plotly_chart(fig_ood, use_container_width=True)

    fig_nis = px.histogram(fusion_df, x="pct_nis_in_bounds", nbins=25, title="Kalman NIS Consistency Across 256 Scenarios (% in 95% χ² Bounds)")
    st.plotly_chart(fig_nis, use_container_width=True)

    st.subheader("Unsupported / OOD Windows (CV Test Folds)")
    unsup = oof_u[~oof_u["supported"].to_numpy(bool)][
        ["scenario_id", "window_idx", "road_class", "speed_kmh", "maha_dist", "aw_true", "pred_hybrid"]
    ]
    st.dataframe(unsup.head(int(cfg["app"]["max_table_rows"])), use_container_width=True, hide_index=True)


def main() -> None:
    """Run the Streamlit dashboard application."""
    cfg = load_dashboard_config()
    st.set_page_config(page_title=cfg["app"]["title"], layout=cfg["app"]["layout"])
    st.title(cfg["app"]["title"])

    paths = cfg["paths"]
    sub_cfgs = load_sub_configs(paths)
    ov = load_overview_tables(paths)
    art = load_model_artifacts(paths)
    comfort_df = ov["comfort"]
    fusion_df = ov["fusion"]
    oof_unc_df = art["oof_uncertainty"]

    # Sidebar navigation & scenario filters
    st.sidebar.title("Controls")
    page = st.sidebar.radio("Page", cfg["pages"])

    road_opts = sorted(comfort_df["road_class"].unique().tolist())
    sel_roads = st.sidebar.multiselect("Road Class", road_opts, default=road_opts)
    damp_opts = sorted(comfort_df["damping_setting"].unique().tolist())
    sel_damps = st.sidebar.multiselect("Damping Setting", damp_opts, default=damp_opts)

    sp_min, sp_max = float(comfort_df["speed_kmh"].min()), float(comfort_df["speed_kmh"].max())
    sel_speed = st.sidebar.slider("Speed [km/h]", sp_min, sp_max, (sp_min, sp_max))

    ms_min, ms_max = float(comfort_df["sprung_mass_kg"].min()), float(comfort_df["sprung_mass_kg"].max())
    sel_mass = st.sidebar.slider("Sprung Mass [kg]", ms_min, ms_max, (ms_min, ms_max))

    filt_df = comfort_df[
        comfort_df["road_class"].isin(sel_roads)
        & comfort_df["damping_setting"].isin(sel_damps)
        & comfort_df["speed_kmh"].between(sel_speed[0], sel_speed[1])
        & comfort_df["sprung_mass_kg"].between(sel_mass[0], sel_mass[1])
    ]
    if len(filt_df) == 0:
        st.error("No scenarios match the current sidebar filters.")
        return

    scenario_id = st.sidebar.selectbox("Scenario", filt_df["scenario_id"].tolist())

    # Global unsupported warning banner for selected scenario
    sc_support = oof_unc_df[oof_unc_df["scenario_id"] == scenario_id]["supported"].to_numpy(bool)
    if len(sc_support) > 0 and not sc_support.all():
        n_unsup = int((~sc_support).sum())
        st.warning(
            f"Selected scenario `{scenario_id}` has {n_unsup}/{len(sc_support)} unsupported (OOD) windows. "
            "Predictions may have elevated error."
        )

    if page == cfg["pages"][0]:
        render_overview(filt_df, fusion_df, sub_cfgs, int(cfg["app"]["max_table_rows"]))
    elif page == cfg["pages"][1]:
        render_raw_vs_fused(scenario_id, paths)
    elif page == cfg["pages"][2]:
        render_simulation(scenario_id, paths)
    elif page == cfg["pages"][3]:
        render_comfort(scenario_id, comfort_df, oof_unc_df, sub_cfgs["comfort_config"]["comfort_thresholds_m_s2"])
    elif page == cfg["pages"][4]:
        render_scenario_comparison(oof_unc_df, comfort_df, list(cfg["thresholds"]["speed_bins_kmh"]))
    elif page == cfg["pages"][5]:
        render_recommender(scenario_id, art["recommender"])
    else:
        render_validation(art, fusion_df, cfg)


if __name__ == "__main__":
    main()

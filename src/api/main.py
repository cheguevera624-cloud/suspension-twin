"""FastAPI service for Suspension Digital Twin playback, comfort prediction, and recommendation."""

from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.comfort.iso2631 import comfort_class
from src.models.ood import score_ood_gate
from src.models.twin_baseline import simulate_twin_from_fused_road


def _predict_heteroscedastic_lgbm(
    mean_pipe: Any,
    var_pipe: Any,
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    min_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict residual mean and aleatoric std dev without importing torch/mlflow."""
    features = num_cols + cat_cols
    mu = mean_pipe.predict(df[features])
    log_var = var_pipe.predict(df[features])
    sigma = np.maximum(np.sqrt(np.exp(np.clip(log_var, -20.0, 10.0))), float(min_sigma))
    return mu, sigma


class PredictRequest(BaseModel):
    """Input payload for ride comfort prediction."""

    road_class: Literal["A", "B", "C", "D", "E"]
    speed_kmh: float = Field(..., gt=0.0, le=200.0)
    sprung_mass_kg: float = Field(..., gt=50.0, le=1000.0)
    damping_setting: Literal["soft", "medium", "firm"]


class RecommendRequest(BaseModel):
    """Input payload for damping setting recommendation."""

    road_class: Literal["A", "B", "C", "D", "E"]
    speed_kmh: float = Field(..., gt=0.0, le=200.0)
    sprung_mass_kg: float = Field(..., gt=50.0, le=1000.0)


@lru_cache(maxsize=1)
def _load_artifacts(api_config_path: str = "configs/api.yaml") -> dict[str, Any]:
    """Load all saved configs, tables, and serialized model bundle once."""
    with Path(api_config_path).open("r", encoding="utf-8") as f:
        api_cfg = yaml.safe_load(f)
    paths = dict(api_cfg["paths"])

    # Allow overriding the data directory via DATA_DIR env var
    base_dir = os.environ.get("DATA_DIR") or str(paths.get("data_dir", "demo_data"))
    default_base = str(paths.get("data_dir", "demo_data"))
    if base_dir != default_base:
        for k, v in list(paths.items()):
            if isinstance(v, str) and v.startswith(f"{default_base}/"):
                paths[k] = f"{base_dir}/{v[len(default_base) + 1:]}"

    with Path(paths["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)
    with Path(paths["comfort_config"]).open("r", encoding="utf-8") as f:
        comfort_cfg = yaml.safe_load(f)

    comfort_df = pd.read_parquet(paths["comfort_table"])
    available_ids = {p.stem for p in Path(paths["raw_dir"]).glob("*.parquet")}
    if available_ids:
        comfort_df = comfort_df[comfort_df["scenario_id"].isin(available_ids)].copy()

    oof_unc_df = pd.read_parquet(paths["oof_uncertainty"])
    sup_by_scen = (
        oof_unc_df.groupby("scenario_id")["supported"].all().rename("supported").reset_index()
    )
    scenarios_df = comfort_df.merge(sup_by_scen, on="scenario_id", how="left")
    scenarios_df["supported"] = scenarios_df["supported"].fillna(False).astype(bool)

    window_df = pd.read_parquet(paths["window_dataset"])
    bundle = joblib.load(paths["inference_bundle"])
    metrics_sum = pd.read_csv(paths["metrics_summary"]).replace({np.nan: None})
    phase6_sum = pd.read_csv(paths["phase6_summary"]).replace({np.nan: None})
    ablation_sum = pd.read_csv(paths["ablation_summary"]).replace({np.nan: None})
    rec_df = pd.read_parquet(paths["recommender_results"])

    return {
        "api_cfg": api_cfg["api"],
        "data_dir": base_dir,
        "paths": paths,
        "scenarios_cfg": scenarios_cfg,
        "comfort_cfg": comfort_cfg,
        "scenarios_df": scenarios_df,
        "window_df": window_df,
        "bundle": bundle,
        "metrics_summary": metrics_sum,
        "phase6_summary": phase6_sum,
        "ablation_summary": ablation_sum,
        "recommender_df": rec_df,
    }


def _to_json_list(arr: np.ndarray) -> list[float | None]:
    """Convert numpy array to JSON-safe list replacing NaNs with None."""
    return [None if not np.isfinite(v) else float(v) for v in arr]


def _build_template_row(
    window_df: pd.DataFrame,
    road_class: str,
    speed_kmh: float,
    sprung_mass_kg: float,
    damping_setting: str,
) -> pd.DataFrame:
    """Select nearest saved window feature template for counterfactual inference."""
    sub = window_df[window_df["road_class"] == road_class]
    if len(sub) == 0:
        sub = window_df
    dist = ((sub["speed_kmh"] - speed_kmh) / 40.0) ** 2 + (
        (sub["sprung_mass_kg"] - sprung_mass_kg) / 75.0
    ) ** 2
    best_row = sub.loc[[dist.idxmin()]].copy()
    best_row["road_class"] = road_class
    best_row["speed_kmh"] = float(speed_kmh)
    best_row["sprung_mass_kg"] = float(sprung_mass_kg)
    best_row["damping_setting"] = damping_setting
    return best_row


def _predict_row(row_df: pd.DataFrame, art: dict[str, Any]) -> dict[str, Any]:
    """Run saved heteroscedastic LightGBM, conformal interval, and OOD gate."""
    bundle = art["bundle"]
    mu_res, sigma = _predict_heteroscedastic_lgbm(
        bundle["mean_pipe"],
        bundle["var_pipe"],
        row_df,
        bundle["num_cols"],
        bundle["cat_cols"],
        min_sigma=bundle["min_sigma"],
    )
    aw_pred = float(row_df["aw_twin"].iloc[0] + mu_res[0])
    half_w = float(bundle["conformal_q"] * sigma[0])
    ci_lower = aw_pred - half_w
    ci_upper = aw_pred + half_w

    ood_df = score_ood_gate(bundle["ood_gate"], row_df)
    supported = bool(ood_df["supported"].iloc[0])
    maha_dist = float(ood_df["maha_dist"].iloc[0])
    iso_cls = comfort_class(aw_pred, art["comfort_cfg"]["comfort_thresholds_m_s2"])

    mean_pipe = bundle["mean_pipe"]
    prep = mean_pipe.named_steps["prep"]
    lgbm_model = mean_pipe.named_steps["model"]
    feat_cols = list(bundle["num_cols"]) + list(bundle["cat_cols"])
    X_t = prep.transform(row_df[feat_cols])
    feat_names = list(prep.get_feature_names_out())
    contribs = lgbm_model.predict(X_t, pred_contrib=True)[0]
    shap_top = sorted(
        [{"feature": str(n), "value": float(v)} for n, v in zip(feat_names, contribs[:-1])],
        key=lambda d: abs(d["value"]),
        reverse=True,
    )[:6]

    return {
        "aw_pred": aw_pred,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "sigma": float(sigma[0]),
        "supported": supported,
        "maha_dist": maha_dist,
        "comfort_class": iso_cls,
        "shap_base_value": float(contribs[-1]),
        "shap_top": shap_top,
    }


_cors_raw = os.environ.get("CORS_ORIGINS", "http://localhost:5173")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]

app = FastAPI(title="Suspension Digital Twin API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint verifying saved artifacts and scenario count."""
    art = _load_artifacts()
    return {
        "status": "ok",
        "data_dir": art["data_dir"],
        "scenarios_count": len(art["scenarios_df"]),
    }


@app.get("/scenarios")
def get_scenarios(
    road_class: str | None = Query(default=None),
    damping_setting: str | None = Query(default=None),
    min_speed_kmh: float | None = Query(default=None),
    max_speed_kmh: float | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Return scenario metadata and comfort summaries with optional filters."""
    df = _load_artifacts()["scenarios_df"].copy()
    if road_class is not None:
        df = df[df["road_class"] == road_class]
    if damping_setting is not None:
        df = df[df["damping_setting"] == damping_setting]
    if min_speed_kmh is not None:
        df = df[df["speed_kmh"] >= min_speed_kmh]
    if max_speed_kmh is not None:
        df = df[df["speed_kmh"] <= max_speed_kmh]
    return df.to_dict(orient="records")


@app.get("/playback/{scenario_id}")
def get_playback(scenario_id: str) -> dict[str, Any]:
    """Return 5 s of scenario signals downsampled to 100 Hz (500 points)."""
    art = _load_artifacts()
    paths = art["paths"]
    if scenario_id not in set(art["scenarios_df"]["scenario_id"]):
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.")

    raw_df = pd.read_parquet(Path(paths["raw_dir"]) / f"{scenario_id}.parquet")
    meas_b = pd.read_parquet(Path(paths["measured_dir"]) / f"{scenario_id}_body_acc.parquet")
    meas_s = pd.read_parquet(
        Path(paths["measured_dir"]) / f"{scenario_id}_suspension_travel.parquet"
    )
    proc_df = pd.read_parquet(Path(paths["processed_dir"]) / f"{scenario_id}.parquet")
    fused_df = pd.read_parquet(Path(paths["fused_dir"]) / f"{scenario_id}.parquet")
    twin_df = simulate_twin_from_fused_road(fused_df, art["scenarios_cfg"])

    # Common grid over configured duration & sample rate (e.g. 5s @ 100 Hz = 500 samples)
    api_settings = art["api_cfg"]
    fs_out = int(api_settings["playback_rate_hz"])
    dur_out = float(api_settings["playback_duration_s"])
    t_100 = np.arange(0.0, dur_out, 1.0 / fs_out)

    def _interp_col(t_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
        return np.interp(t_100, t_src, y_src)

    # Nearest-neighbor sample for processed/measured so NaN dropouts are preserved
    idx_proc = np.searchsorted(proc_df["time_s"].to_numpy(), t_100, side="left")
    idx_proc = np.clip(idx_proc, 0, len(proc_df) - 1)
    idx_mb = np.clip(np.searchsorted(meas_b["time_s"].to_numpy(), t_100, side="left"), 0, len(meas_b) - 1)
    idx_ms = np.clip(np.searchsorted(meas_s["time_s"].to_numpy(), t_100, side="left"), 0, len(meas_s) - 1)

    t_fused = fused_df["time_s"].to_numpy()
    t_raw = raw_df["time_s"].to_numpy()

    raw_b_100 = meas_b["body_acc"].to_numpy()[idx_mb]
    raw_s_100 = meas_s["suspension_travel"].to_numpy()[idx_ms]
    dropout_mask = (
        ~np.isfinite(raw_b_100)
        | ~np.isfinite(raw_s_100)
        | ~proc_df["mask_body_acc"].to_numpy()[idx_proc].astype(bool)
        | ~proc_df["mask_suspension_travel"].to_numpy()[idx_proc].astype(bool)
    )
    anomaly_mask = (
        proc_df["anomaly_flag_body_acc"].to_numpy()[idx_proc].astype(bool)
        | proc_df["anomaly_flag_suspension_travel"].to_numpy()[idx_proc].astype(bool)
    )

    return {
        "scenario_id": scenario_id,
        "sample_rate_hz": fs_out,
        "time_s": _to_json_list(t_100),
        "raw_body_acc": _to_json_list(raw_b_100),
        "processed_body_acc": _to_json_list(proc_df["body_acc"].to_numpy()[idx_proc]),
        "fused_body_acc": _to_json_list(_interp_col(t_fused, fused_df["body_acc_est"].to_numpy())),
        "raw_suspension_travel": _to_json_list(raw_s_100),
        "processed_suspension_travel": _to_json_list(
            proc_df["suspension_travel"].to_numpy()[idx_proc]
        ),
        "fused_suspension_travel": _to_json_list(
            _interp_col(t_fused, fused_df["suspension_travel_est"].to_numpy())
        ),
        "fused_body_disp": _to_json_list(_interp_col(t_fused, fused_df["z_s"].to_numpy())),
        "fused_wheel_disp": _to_json_list(_interp_col(t_fused, fused_df["z_u"].to_numpy())),
        "fused_road_elevation": _to_json_list(_interp_col(t_fused, fused_df["z_r"].to_numpy())),
        "fused_road_std": _to_json_list(_interp_col(t_fused, fused_df["std_z_r"].to_numpy())),
        "true_road_elevation": _to_json_list(
            _interp_col(t_raw, raw_df["road_elevation_m"].to_numpy())
        ),
        "twin_body_acc": _to_json_list(
            _interp_col(twin_df["time_s"].to_numpy(), twin_df["body_acc_m_s2"].to_numpy())
        ),
        "dropout_mask": [bool(v) for v in dropout_mask],
        "anomaly_mask": [bool(v) for v in anomaly_mask],
    }


@app.post("/predict")
def predict_comfort(req: PredictRequest) -> dict[str, Any]:
    """Predict ISO 2631-1 aw with 90% conformal interval and OOD support flag."""
    art = _load_artifacts()
    row_df = _build_template_row(
        art["window_df"],
        req.road_class,
        req.speed_kmh,
        req.sprung_mass_kg,
        req.damping_setting,
    )
    res = _predict_row(row_df, art)
    return {**req.model_dump(), **res}


@app.post("/recommend")
def recommend_damping(req: RecommendRequest) -> dict[str, Any]:
    """Evaluate all 3 damping settings and recommend the one with lowest UCB."""
    art = _load_artifacts()
    damping_options = list(art["api_cfg"]["damping_options"])
    options = []
    for damp in damping_options:
        row_df = _build_template_row(
            art["window_df"],
            req.road_class,
            req.speed_kmh,
            req.sprung_mass_kg,
            damp,
        )
        pred = _predict_row(row_df, art)
        options.append({"damping_setting": damp, **pred})

    best = min(options, key=lambda o: o["ci_upper"])
    return {
        "road_class": req.road_class,
        "speed_kmh": req.speed_kmh,
        "sprung_mass_kg": req.sprung_mass_kg,
        "recommended_damping": best["damping_setting"],
        "supported": best["supported"],
        "options": options,
    }


@app.get("/validation")
def get_validation_summary() -> dict[str, Any]:
    """Return CV vs stress metrics, Phase 6 uncertainty/OOD summary, and ablation table."""
    art = _load_artifacts()
    rec_df = art["recommender_df"]
    return {
        "metrics_summary": art["metrics_summary"].to_dict(orient="records"),
        "phase6_summary": art["phase6_summary"].to_dict(orient="records"),
        "ablation_summary": art["ablation_summary"].to_dict(orient="records"),
        "recommender_accuracy": float(rec_df["correct"].mean()),
        "recommender_count": len(rec_df),
    }

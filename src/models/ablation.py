"""Ablation study: no Kalman fusion, no physics baseline, and no uncertainty/OOD gate."""

import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.comfort.iso2631 import crest_factor, load_comfort_config, vdv, weighted_rms
from src.models.comfort_model import build_lgbm_pipeline
from src.models.dataset import compute_band_powers, load_models_config
from src.models.uncertainty import split_conformal_intervals


def _build_processed_only_dataset(
    base_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Replace fused features with processed-only (no Kalman) features."""
    paths = cfg["paths"]
    comfort_cfg = load_comfort_config(paths["comfort_config"])
    wk_cfg = comfort_cfg["wk_filter"]
    min_valid = int(comfort_cfg["metrics"]["min_valid_samples"])
    bands_hz: list[list[float]] = cfg["features"]["band_power_hz"]
    processed_dir = Path(paths["processed_dir"])

    cache: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []

    for row in base_df.itertuples(index=False):
        sid = str(row.scenario_id)
        if sid not in cache:
            cache[sid] = pd.read_parquet(processed_dir / f"{sid}.parquet")
        p_df = cache[sid]
        win = p_df[(p_df["time_s"] >= float(row.t_start_s)) & (p_df["time_s"] < float(row.t_end_s))]
        t_w = win["time_s"].to_numpy()
        fs = 1.0 / float(t_w[1] - t_w[0])

        b_raw = win["body_acc"].to_numpy()
        b_valid = np.isfinite(b_raw)
        b_interp = (
            np.interp(np.arange(len(b_raw)), np.flatnonzero(b_valid), b_raw[b_valid])
            if b_valid.sum() >= 2
            else np.zeros_like(b_raw)
        )

        s_raw = win["suspension_travel"].to_numpy()
        s_valid = np.isfinite(s_raw)
        s_interp = (
            np.interp(np.arange(len(s_raw)), np.flatnonzero(s_valid), s_raw[s_valid])
            if s_valid.sum() >= 2
            else np.zeros_like(s_raw)
        )

        aw_p = weighted_rms(b_raw, fs, wk_cfg, min_valid_samples=min_valid)
        vdv_p = vdv(b_raw, fs, wk_cfg, min_valid_samples=min_valid)
        crest_p = crest_factor(b_raw, fs, wk_cfg, min_valid_samples=min_valid)
        if np.isnan(aw_p):
            aw_p, vdv_p, crest_p = 0.0, 0.0, 0.0

        bp = compute_band_powers(b_interp, fs, bands_hz)
        rows.append(
            {
                "scenario_id": sid,
                "window_idx": int(row.window_idx),
                "aw_true": float(row.aw_true),
                "aw_fused": float(aw_p),
                **bp,
                "crest_fused": float(crest_p),
                "vdv_fused": float(vdv_p),
                "susp_travel_rms_fused": float(np.sqrt(np.mean(s_interp**2))),
                "mean_kalman_std": 0.0,
                "valid_fraction": float(win["mask_body_acc"].to_numpy(dtype=bool).mean()),
                "speed_kmh": float(row.speed_kmh),
                "sprung_mass_kg": float(row.sprung_mass_kg),
                "damping_setting": str(row.damping_setting),
                "road_class": str(row.road_class),
            }
        )
    return pd.DataFrame(rows)


def _eval_direct_conformal_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    lgbm_params: dict[str, Any],
    cal_fraction: float,
    alpha: float,
    min_sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit heteroscedastic direct LightGBM + split conformal on one train/test split."""
    features = num_cols + cat_cols
    gss = GroupShuffleSplit(n_splits=1, test_size=cal_fraction, random_state=seed)
    prop_i, cal_i = next(gss.split(train_df, train_df["aw_true"], groups=train_df["scenario_id"]))
    prop_df = train_df.iloc[prop_i]
    cal_df = train_df.iloc[cal_i]

    # Inner OOF residuals for variance model
    y_prop = prop_df["aw_true"].to_numpy()
    groups = prop_df["scenario_id"].to_numpy()
    oof_sq = np.zeros(len(prop_df), dtype=float)
    gkf = GroupKFold(n_splits=min(3, int(prop_df["scenario_id"].nunique())))
    for tr_i, va_i in gkf.split(prop_df, y_prop, groups=groups):
        pm = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
        pm.fit(prop_df.iloc[tr_i][features], y_prop[tr_i])
        err = y_prop[va_i] - pm.predict(prop_df.iloc[va_i][features])
        oof_sq[va_i] = np.maximum(err**2, min_sigma**2)

    mean_p = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
    mean_p.fit(prop_df[features], y_prop)
    var_p = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
    var_p.fit(prop_df[features], np.log(oof_sq))

    pred_cal = mean_p.predict(cal_df[features])
    sig_cal = np.maximum(np.sqrt(np.exp(np.clip(var_p.predict(cal_df[features]), -20.0, 10.0))), min_sigma)
    pred_test = mean_p.predict(test_df[features])
    sig_test = np.maximum(np.sqrt(np.exp(np.clip(var_p.predict(test_df[features]), -20.0, 10.0))), min_sigma)

    lo, hi, _ = split_conformal_intervals(
        cal_df["aw_true"].to_numpy(), pred_cal, sig_cal, pred_test, sig_test, alpha, min_sigma
    )
    return pred_test, lo, hi


def _run_direct_ablation(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    """Run 5-fold GroupKFold CV and stress split for a direct LightGBM variant."""
    num_cols = list(cfg["features"]["numeric_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])
    lgbm_params = dict(cfg["lightgbm"])
    unc_cfg = cfg["uncertainty"]
    cal_frac = float(unc_cfg["cal_fraction"])
    alpha = float(unc_cfg["conformal_alpha"])
    min_sigma = float(unc_cfg["min_sigma"])
    seed = int(cfg["seed"])

    # CV
    gkf = GroupKFold(n_splits=int(cfg["cv"]["n_splits"]))
    oof_pred = np.zeros(len(df), dtype=float)
    oof_cov = np.zeros(len(df), dtype=bool)
    for f_idx, (tr_i, te_i) in enumerate(gkf.split(df, df["aw_true"], groups=df["scenario_id"])):
        p, lo, hi = _eval_direct_conformal_split(
            df.iloc[tr_i], df.iloc[te_i], num_cols, cat_cols, lgbm_params, cal_frac, alpha, min_sigma, seed + f_idx
        )
        oof_pred[te_i] = p
        y_te = df.iloc[te_i]["aw_true"].to_numpy()
        oof_cov[te_i] = (y_te >= lo) & (y_te <= hi)

    # Stress
    st_cfg = cfg["stress_split"]
    tr_m = df["road_class"].isin(st_cfg["train_road_classes"]) & (df["speed_kmh"] < float(st_cfg["train_max_speed_kmh"]))
    te_m = df["road_class"].isin(st_cfg["test_road_classes"]) & (df["speed_kmh"] >= float(st_cfg["test_min_speed_kmh"]))
    st_pred, st_lo, st_hi = _eval_direct_conformal_split(
        df[tr_m], df[te_m], num_cols, cat_cols, lgbm_params, cal_frac, alpha, min_sigma, seed + 99
    )
    y_st = df.loc[te_m, "aw_true"].to_numpy()

    return {
        "cv_mae": float(mean_absolute_error(df["aw_true"], oof_pred)),
        "cv_r2": float(r2_score(df["aw_true"], oof_pred)),
        "cv_coverage_90": float(oof_cov.mean()),
        "stress_mae": float(mean_absolute_error(y_st, st_pred)),
        "stress_r2": float(r2_score(y_st, st_pred)),
        "stress_coverage_90": float(((y_st >= st_lo) & (y_st <= st_hi)).mean()),
    }


def run_ablation_study(config_path: Path | str = "configs/models.yaml") -> pd.DataFrame:
    """Run all 3 ablations against the full Phase 6 system and save summary CSV."""
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    p6_paths = cfg["phase6_paths"]

    base_df = pd.read_parquet(paths["dataset_path"])
    oof_u = pd.read_parquet(p6_paths["oof_uncertainty_path"])
    stress_u = pd.read_parquet(p6_paths["stress_uncertainty_path"])

    # Full system (reference)
    full_row = {
        "variant": "Full System (Kalman + Physics + Uncertainty + OOD)",
        "cv_mae": float(mean_absolute_error(oof_u["aw_true"], oof_u["pred_hybrid"])),
        "cv_r2": float(r2_score(oof_u["aw_true"], oof_u["pred_hybrid"])),
        "cv_coverage_90": float(oof_u["covered_90"].mean()),
        "stress_mae": float(mean_absolute_error(stress_u["aw_true"], stress_u["pred_hybrid"])),
        "stress_r2": float(r2_score(stress_u["aw_true"], stress_u["pred_hybrid"])),
        "stress_coverage_90": float(stress_u["covered_90"].mean()),
    }

    # Ablation 1: No Kalman fusion (processed raw signals)
    proc_only_df = _build_processed_only_dataset(base_df, cfg)
    ab1 = _run_direct_ablation(proc_only_df, cfg)
    ab1_row = {"variant": "1. No Kalman Fusion (processed signals only)", **ab1}

    # Ablation 2: No physics baseline (LightGBM only)
    ab2 = _run_direct_ablation(base_df, cfg)
    ab2_row = {"variant": "2. No Physics Twin (baseline LightGBM only)", **ab2}

    # Ablation 3: No uncertainty / OOD gate (point prediction, no conformal intervals)
    ab3_row = {
        "variant": "3. No Uncertainty / OOD Gate (point pred only)",
        "cv_mae": full_row["cv_mae"],
        "cv_r2": full_row["cv_r2"],
        "cv_coverage_90": float("nan"),
        "stress_mae": full_row["stress_mae"],
        "stress_r2": full_row["stress_r2"],
        "stress_coverage_90": float("nan"),
    }

    ablation_df = pd.DataFrame([full_row, ab1_row, ab2_row, ab3_row])
    out_path = Path(p6_paths["ablation_summary_path"])
    ablation_df.to_csv(out_path, index=False)

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(str(cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(str(cfg["mlflow"]["experiment_name"]))
    with mlflow.start_run(run_name="phase7_ablation_study"):
        mlflow.log_artifact(str(out_path))

    return ablation_df


if __name__ == "__main__":
    df_out = run_ablation_study()
    print(df_out.to_string(index=False))

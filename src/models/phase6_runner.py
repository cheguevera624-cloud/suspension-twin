"""Phase 6 orchestrator: uncertainty, 1D-CNN ensemble, conformal, OOD gate, and recommender."""

import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import yaml

from src.comfort.iso2631 import load_comfort_config
from src.models.calibrate_twin import calibrate_nominal_twin_params
from src.models.comfort_model import compute_regression_metrics
from src.models.dataset import load_models_config
from src.models.ood import fit_ood_gate, score_ood_gate
from src.models.recommender import recommend_damping_for_scenarios
from src.models.tuner import tune_lightgbm_optuna
from src.models.uncertainty import (
    encode_tabular_for_cnn,
    extract_window_tensors,
    fit_heteroscedastic_lgbm,
    predict_heteroscedastic_lgbm,
    run_cnn_ensemble,
    split_conformal_intervals,
)


def _evaluate_split_with_uncertainty(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_sig_train: np.ndarray,
    X_sig_test: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    lgbm_params_override: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Fit heteroscedastic LGBM, 1D-CNN ensemble, split conformal, and OOD gate on one split."""
    unc_cfg = cfg["uncertainty"]
    cnn_cfg = unc_cfg["cnn_ensemble"]
    num_cols = [*cfg["features"]["numeric_columns"], "aw_twin"]
    cat_cols = list(cfg["features"]["categorical_columns"])
    lgbm_params = dict(cfg["lightgbm"]) if lgbm_params_override is None else dict(lgbm_params_override)
    min_sigma = float(unc_cfg["min_sigma"])
    alpha = float(unc_cfg["conformal_alpha"])

    # Scenario-grouped calibration split inside training set
    gss = GroupShuffleSplit(
        n_splits=1, test_size=float(unc_cfg["cal_fraction"]), random_state=seed
    )
    proper_idx, cal_idx = next(
        gss.split(train_df, train_df["aw_true"], groups=train_df["scenario_id"])
    )
    proper_df = train_df.iloc[proper_idx]
    cal_df = train_df.iloc[cal_idx]
    assert set(proper_df["scenario_id"]).isdisjoint(set(cal_df["scenario_id"]))

    # 1. Heteroscedastic LightGBM (aleatoric uncertainty)
    mean_pipe, var_pipe = fit_heteroscedastic_lgbm(
        proper_df, num_cols, cat_cols, lgbm_params, min_sigma=min_sigma
    )
    mu_lgb_cal, sig_alea_cal = predict_heteroscedastic_lgbm(
        mean_pipe, var_pipe, cal_df, num_cols, cat_cols, min_sigma=min_sigma
    )
    mu_lgb_test, sig_alea_test = predict_heteroscedastic_lgbm(
        mean_pipe, var_pipe, test_df, num_cols, cat_cols, min_sigma=min_sigma
    )

    # 2. 5-member 1D-CNN Deep Ensemble (epistemic uncertainty)
    X_tab_prop, [X_tab_cal, X_tab_test] = encode_tabular_for_cnn(
        proper_df, [cal_df, test_df], num_cols, cat_cols
    )
    [mu_cnn_cal, mu_cnn_test], [sig_epi_cal, sig_epi_test] = run_cnn_ensemble(
        X_sig_tr=X_sig_train[proper_idx],
        X_tab_tr=X_tab_prop,
        y_res_tr=proper_df["residual_target"].to_numpy(),
        X_sig_eval_list=[X_sig_train[cal_idx], X_sig_test],
        X_tab_eval_list=[X_tab_cal, X_tab_test],
        cnn_cfg=cnn_cfg,
        base_seed=seed,
    )

    # Combine hybrid predictions and total uncertainty
    pred_hybrid_cal = cal_df["aw_twin"].to_numpy() + mu_lgb_cal
    pred_hybrid_test = test_df["aw_twin"].to_numpy() + mu_lgb_test
    pred_ens_cal = cal_df["aw_twin"].to_numpy() + mu_cnn_cal
    pred_ens_test = test_df["aw_twin"].to_numpy() + mu_cnn_test

    sigma_cal = np.sqrt(sig_alea_cal**2 + sig_epi_cal**2)
    sigma_test = np.sqrt(sig_alea_test**2 + sig_epi_test**2)

    ci_lo, ci_hi, q_90 = split_conformal_intervals(
        y_cal_true=cal_df["aw_true"].to_numpy(),
        y_cal_pred=pred_hybrid_cal,
        sigma_cal=sigma_cal,
        y_test_pred=pred_hybrid_test,
        sigma_test=sigma_test,
        alpha=alpha,
        min_sigma=min_sigma,
    )

    # Calibration curve levels
    cal_levels: list[float] = list(unc_cfg["calibration_levels"])
    cal_cols: dict[str, np.ndarray] = {}
    for lvl in cal_levels:
        lo_l, hi_l, _ = split_conformal_intervals(
            y_cal_true=cal_df["aw_true"].to_numpy(),
            y_cal_pred=pred_hybrid_cal,
            sigma_cal=sigma_cal,
            y_test_pred=pred_hybrid_test,
            sigma_test=sigma_test,
            alpha=1.0 - float(lvl),
            min_sigma=min_sigma,
        )
        y_t = test_df["aw_true"].to_numpy()
        cal_cols[f"covered_{int(round(lvl * 100))}"] = (y_t >= lo_l) & (y_t <= hi_l)

    # 3. OOD Gate fitted on full training fold
    ood_gate = fit_ood_gate(
        train_df, list(cfg["features"]["numeric_columns"]), cfg["ood_gate"], seed=seed
    )
    ood_scores = score_ood_gate(ood_gate, test_df)

    out_df = test_df[
        ["scenario_id", "window_idx", "road_class", "speed_kmh", "aw_true", "aw_twin"]
    ].copy()
    out_df["pred_hybrid"] = pred_hybrid_test
    out_df["pred_ensemble"] = pred_ens_test
    out_df["sigma_aleatoric"] = sig_alea_test
    out_df["sigma_epistemic"] = sig_epi_test
    out_df["sigma_total"] = sigma_test
    out_df["ci_lower"] = ci_lo
    out_df["ci_upper"] = ci_hi
    out_df["ci_width"] = ci_hi - ci_lo
    out_df["covered_90"] = (out_df["aw_true"] >= ci_lo) & (out_df["aw_true"] <= ci_hi)
    for k, v in cal_cols.items():
        out_df[k] = v
    for col in ood_scores.columns:
        out_df[col] = ood_scores[col].to_numpy()

    return out_df, q_90


def run_phase6(config_path: Path | str = "configs/models.yaml") -> dict[str, Any]:
    """Run full Phase 6 uncertainty, OOD gate, and damping recommender pipeline."""
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    p6_paths = cfg["phase6_paths"]
    cnn_cfg = cfg["uncertainty"]["cnn_ensemble"]
    base_seed = int(cfg["seed"])

    df = pd.read_parquet(paths["dataset_path"])
    X_sig_all = extract_window_tensors(
        df,
        fused_dir=paths["fused_dir"],
        signal_channels=list(cnn_cfg["signal_channels"]),
        expected_seq_len=int(cnn_cfg["expected_seq_len"]),
    )

    # 1. GroupKFold CV (with Optuna tuning & twin calibration on training scenarios only)
    gkf = GroupKFold(n_splits=int(cfg["cv"]["n_splits"]))
    splits = list(gkf.split(df, df["aw_true"], groups=df["scenario_id"]))

    first_tr_df = df.iloc[splits[0][0]]
    num_cols = [*cfg["features"]["numeric_columns"], "aw_twin"]
    cat_cols = list(cfg["features"]["categorical_columns"])
    tuned_lgbm_params = tune_lightgbm_optuna(
        first_tr_df,
        num_cols,
        cat_cols,
        target_col="residual_target",
        n_trials=int(cfg.get("optuna", {}).get("n_trials", 15)),
        seed=base_seed,
    )

    with Path(paths["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)
    comfort_cfg = load_comfort_config(paths["comfort_config"])
    comfort_df = pd.read_parquet(paths["comfort_table"])
    calibrated_twin = calibrate_nominal_twin_params(
        train_scenario_ids=set(first_tr_df["scenario_id"].unique()),
        comfort_df=comfort_df,
        fused_dir=paths["fused_dir"],
        scenarios_cfg=scenarios_cfg,
        wk_cfg=comfort_cfg["wk_filter"],
        n_calib_scenarios=int(cfg.get("calibration", {}).get("n_calib_scenarios", 20)),
        seed=base_seed,
    )

    cv_parts: list[pd.DataFrame] = []
    q_folds: list[float] = []
    for fold_idx, (tr_i, te_i) in enumerate(splits):
        tr_df = df.iloc[tr_i]
        te_df = df.iloc[te_i]
        assert set(tr_df["scenario_id"]).isdisjoint(set(te_df["scenario_id"]))
        part_df, q_f = _evaluate_split_with_uncertainty(
            tr_df,
            te_df,
            X_sig_all[tr_i],
            X_sig_all[te_i],
            cfg,
            seed=base_seed + fold_idx * 10,
            lgbm_params_override=tuned_lgbm_params,
        )
        part_df["fold"] = fold_idx
        cv_parts.append(part_df)
        q_folds.append(q_f)

    oof_unc_df = pd.concat(cv_parts, ignore_index=True)

    # 2. Stress Split
    st_cfg = cfg["stress_split"]
    tr_mask = df["road_class"].isin(st_cfg["train_road_classes"]) & (
        df["speed_kmh"] < float(st_cfg["train_max_speed_kmh"])
    )
    te_mask = df["road_class"].isin(st_cfg["test_road_classes"]) & (
        df["speed_kmh"] >= float(st_cfg["test_min_speed_kmh"])
    )
    tr_idx = np.flatnonzero(tr_mask.to_numpy())
    te_idx = np.flatnonzero(te_mask.to_numpy())
    stress_unc_df, q_stress = _evaluate_split_with_uncertainty(
        df.iloc[tr_idx],
        df.iloc[te_idx],
        X_sig_all[tr_idx],
        X_sig_all[te_idx],
        cfg,
        seed=base_seed + 99,
        lgbm_params_override=tuned_lgbm_params,
    )

    oof_unc_df.to_parquet(p6_paths["oof_uncertainty_path"], index=False)
    stress_unc_df.to_parquet(p6_paths["stress_uncertainty_path"], index=False)

    # 3. Damping Recommender (fitted on all windows for counterfactual evaluation)
    num_cols = [*cfg["features"]["numeric_columns"], "aw_twin"]
    cat_cols = list(cfg["features"]["categorical_columns"])
    mean_pipe, var_pipe = fit_heteroscedastic_lgbm(
        df, num_cols, cat_cols, dict(cfg["lightgbm"]), min_sigma=float(cfg["uncertainty"]["min_sigma"])
    )
    global_ood = fit_ood_gate(
        df, list(cfg["features"]["numeric_columns"]), cfg["ood_gate"], seed=base_seed
    )
    rec_df = recommend_damping_for_scenarios(
        df, mean_pipe, var_pipe, conformal_q=float(np.mean(q_folds)), ood_gate=global_ood, cfg=cfg
    )

    # Summary metrics
    summary_rows = []
    for split_name, sdf in [("cv", oof_unc_df), ("stress", stress_unc_df)]:
        y_t = sdf["aw_true"].to_numpy()
        rc = sdf["road_class"].to_numpy()
        ens_m = compute_regression_metrics(y_t, sdf["pred_ensemble"].to_numpy(), rc)
        hyb_m = compute_regression_metrics(y_t, sdf["pred_hybrid"].to_numpy(), rc)
        sup = sdf["supported"].to_numpy(dtype=bool)
        err = np.abs(y_t - sdf["pred_hybrid"].to_numpy())
        summary_rows.append(
            {
                "split": split_name,
                "n_rows": len(sdf),
                "n_scenarios": int(sdf["scenario_id"].nunique()),
                "hybrid_mae": hyb_m["mae"],
                "hybrid_rmse": hyb_m["rmse"],
                "hybrid_r2": hyb_m["r2"],
                "ensemble_mae": ens_m["mae"],
                "ensemble_rmse": ens_m["rmse"],
                "ensemble_r2": ens_m["r2"],
                "coverage_90": float(sdf["covered_90"].mean()),
                "mean_width_90": float(sdf["ci_width"].mean()),
                "unsupported_rate": float((~sup).mean()),
                "mae_supported": float(err[sup].mean()) if sup.any() else float("nan"),
                "mae_unsupported": float(err[~sup].mean()) if (~sup).any() else float("nan"),
            }
        )

    p6_summary = pd.DataFrame(summary_rows)
    p6_summary.to_csv(p6_paths["phase6_summary_path"], index=False)

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(str(cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(str(cfg["mlflow"]["experiment_name"]))
    with mlflow.start_run(run_name="phase6_uncertainty_ood_recommender"):
        mlflow.log_params({f"tuned_{k}": v for k, v in tuned_lgbm_params.items()})
        mlflow.log_params({f"calib_twin_{k}": round(v, 3) for k, v in calibrated_twin.items()})
        for r in summary_rows:
            sp = r["split"]
            for k, v in r.items():
                if k not in ("split",) and np.isfinite(v):
                    mlflow.log_metric(f"p6_{sp}_{k}", float(v))
        mlflow.log_metric("recommender_accuracy", float(rec_df["correct"].mean()))
        mlflow.log_artifact(p6_paths["phase6_summary_path"])
        mlflow.log_artifact(p6_paths["recommender_path"])

    return {
        "oof_unc_df": oof_unc_df,
        "stress_unc_df": stress_unc_df,
        "p6_summary": p6_summary,
        "rec_df": rec_df,
    }


if __name__ == "__main__":
    run_phase6()

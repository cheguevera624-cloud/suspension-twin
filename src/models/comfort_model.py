"""ML comfort prediction models (baseline, hybrid residual, twin-only) with MLflow logging."""

import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.models.dataset import load_models_config


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    road_classes: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and per-road-class MAE."""
    metrics: dict[str, float] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
    rc_arr = np.asarray(road_classes)
    for rc in sorted(np.unique(rc_arr)):
        mask = rc_arr == rc
        metrics[f"mae_class_{rc}"] = float(mean_absolute_error(y_true[mask], y_pred[mask]))
    return metrics


def build_lgbm_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    lgbm_params: dict[str, Any],
) -> Pipeline:
    """Build preprocessing + LightGBM regressor pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_cols,
            ),
            ("num", "passthrough", numeric_cols),
        ],
        verbose_feature_names_out=False,
    )
    model = LGBMRegressor(**lgbm_params)
    return Pipeline([("prep", preprocessor), ("model", model)])


def run_group_cv(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    """Run GroupKFold CV by ``scenario_id`` for twin-only, baseline, and hybrid models."""
    num_cols = list(cfg["features"]["numeric_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])
    base_features = num_cols + cat_cols
    hybrid_num_cols = [*num_cols, "aw_twin"]
    hybrid_features = hybrid_num_cols + cat_cols
    lgbm_params = dict(cfg["lightgbm"])

    gkf = GroupKFold(n_splits=int(cfg["cv"]["n_splits"]))
    groups = df["scenario_id"].to_numpy()

    oof_pred_base = np.zeros(len(df), dtype=float)
    oof_pred_hyb = np.zeros(len(df), dtype=float)
    oof_folds = np.zeros(len(df), dtype=int)
    importances = np.zeros(len(cat_cols) + len(hybrid_num_cols), dtype=float)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, df["aw_true"], groups=groups)):
        train_sids = set(df.iloc[train_idx]["scenario_id"].unique())
        test_sids = set(df.iloc[test_idx]["scenario_id"].unique())
        assert train_sids.isdisjoint(test_sids), f"Scenario leakage detected in fold {fold_idx}"

        X_tr_b = df.iloc[train_idx][base_features]
        X_te_b = df.iloc[test_idx][base_features]
        y_tr = df.iloc[train_idx]["aw_true"].to_numpy()

        pipe_base = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
        pipe_base.fit(X_tr_b, y_tr)
        oof_pred_base[test_idx] = pipe_base.predict(X_te_b)

        X_tr_h = df.iloc[train_idx][hybrid_features]
        X_te_h = df.iloc[test_idx][hybrid_features]
        res_tr = df.iloc[train_idx]["residual_target"].to_numpy()

        pipe_hyb = build_lgbm_pipeline(hybrid_num_cols, cat_cols, lgbm_params)
        pipe_hyb.fit(X_tr_h, res_tr)
        oof_pred_hyb[test_idx] = (
            df.iloc[test_idx]["aw_twin"].to_numpy() + pipe_hyb.predict(X_te_h)
        )
        oof_folds[test_idx] = fold_idx
        importances += pipe_hyb.named_steps["model"].feature_importances_ / float(gkf.n_splits)

    oof_df = df[
        ["scenario_id", "window_idx", "road_class", "speed_kmh", "aw_true", "aw_twin"]
    ].copy()
    oof_df["fold"] = oof_folds
    oof_df["pred_baseline"] = oof_pred_base
    oof_df["pred_hybrid"] = oof_pred_hyb

    y_true = oof_df["aw_true"].to_numpy()
    rc = oof_df["road_class"].to_numpy()
    summary = [
        {"split": "cv", "model": "twin_only", **compute_regression_metrics(y_true, oof_df["aw_twin"].to_numpy(), rc)},
        {"split": "cv", "model": "baseline", **compute_regression_metrics(y_true, oof_pred_base, rc)},
        {"split": "cv", "model": "hybrid", **compute_regression_metrics(y_true, oof_pred_hyb, rc)},
    ]

    feat_names = cat_cols + hybrid_num_cols
    fi_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    return oof_df, summary, fi_df


def run_stress_split(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate models under domain shift (A-C & speed < 70 -> D-E & speed >= 70)."""
    st_cfg = cfg["stress_split"]
    train_mask = df["road_class"].isin(st_cfg["train_road_classes"]) & (
        df["speed_kmh"] < float(st_cfg["train_max_speed_kmh"])
    )
    test_mask = df["road_class"].isin(st_cfg["test_road_classes"]) & (
        df["speed_kmh"] >= float(st_cfg["test_min_speed_kmh"])
    )

    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()
    assert set(train_df["scenario_id"]).isdisjoint(set(test_df["scenario_id"]))

    num_cols = list(cfg["features"]["numeric_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])
    base_features = num_cols + cat_cols
    hybrid_num_cols = [*num_cols, "aw_twin"]
    hybrid_features = hybrid_num_cols + cat_cols
    lgbm_params = dict(cfg["lightgbm"])

    pipe_base = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
    pipe_base.fit(train_df[base_features], train_df["aw_true"].to_numpy())
    pred_base = pipe_base.predict(test_df[base_features])

    pipe_hyb = build_lgbm_pipeline(hybrid_num_cols, cat_cols, lgbm_params)
    pipe_hyb.fit(train_df[hybrid_features], train_df["residual_target"].to_numpy())
    pred_hyb = test_df["aw_twin"].to_numpy() + pipe_hyb.predict(test_df[hybrid_features])

    stress_df = test_df[
        ["scenario_id", "window_idx", "road_class", "speed_kmh", "aw_true", "aw_twin"]
    ].copy()
    stress_df["pred_baseline"] = pred_base
    stress_df["pred_hybrid"] = pred_hyb

    y_true = stress_df["aw_true"].to_numpy()
    rc = stress_df["road_class"].to_numpy()
    summary = [
        {"split": "stress", "model": "twin_only", **compute_regression_metrics(y_true, stress_df["aw_twin"].to_numpy(), rc)},
        {"split": "stress", "model": "baseline", **compute_regression_metrics(y_true, pred_base, rc)},
        {"split": "stress", "model": "hybrid", **compute_regression_metrics(y_true, pred_hyb, rc)},
    ]
    return stress_df, summary


def train_and_evaluate(
    config_path: Path | str = "configs/models.yaml",
    log_to_mlflow: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train, validate (GroupKFold + stress split), save outputs, and log to MLflow."""
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths["dataset_path"])
    oof_df, cv_summary, fi_df = run_group_cv(df, cfg)
    stress_df, stress_summary = run_stress_split(df, cfg)

    summary_df = pd.DataFrame([*cv_summary, *stress_summary])

    oof_df.to_parquet(paths["oof_path"], index=False)
    stress_df.to_parquet(paths["stress_path"], index=False)
    summary_df.to_csv(paths["metrics_summary_path"], index=False)
    fi_path = models_dir / "feature_importance.csv"
    fi_df.to_csv(fi_path, index=False)

    if log_to_mlflow:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(str(cfg["mlflow"]["tracking_uri"]))
        mlflow.set_experiment(str(cfg["mlflow"]["experiment_name"]))
        with mlflow.start_run(run_name="phase5_comfort_models"):
            mlflow.log_params(
                {
                    "window_s": cfg["windowing"]["window_s"],
                    "cv_n_splits": cfg["cv"]["n_splits"],
                    "n_rows": len(df),
                    "n_scenarios": int(df["scenario_id"].nunique()),
                    **{f"lgbm_{k}": v for k, v in cfg["lightgbm"].items()},
                }
            )
            for row in summary_df.to_dict(orient="records"):
                prefix = f"{row['split']}_{row['model']}"
                for k, v in row.items():
                    if k not in ("split", "model") and np.isfinite(v):
                        mlflow.log_metric(f"{prefix}_{k}", float(v))
            mlflow.log_artifact(paths["oof_path"])
            mlflow.log_artifact(paths["metrics_summary_path"])
            mlflow.log_artifact(str(fi_path))

    return oof_df, stress_df, summary_df, fi_df


if __name__ == "__main__":
    train_and_evaluate()

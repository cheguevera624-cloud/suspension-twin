"""Optuna hyperparameter tuning with scenario-grouped inner CV."""

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from src.models.comfort_model import build_lgbm_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lightgbm_optuna(
    train_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    n_trials: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune LightGBM hyperparameters on training data using inner 3-fold GroupKFold."""
    features = num_cols + cat_cols
    y = train_df[target_col].to_numpy()
    groups = train_df["scenario_id"].to_numpy()
    gkf = GroupKFold(n_splits=min(3, int(train_df["scenario_id"].nunique())))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        maes = []
        for tr_i, va_i in gkf.split(train_df, y, groups=groups):
            pipe = build_lgbm_pipeline(num_cols, cat_cols, params)
            pipe.fit(train_df.iloc[tr_i][features], y[tr_i])
            preds = pipe.predict(train_df.iloc[va_i][features])
            maes.append(mean_absolute_error(y[va_i], preds))
        return float(np.mean(maes))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)
    return {
        **study.best_params,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }

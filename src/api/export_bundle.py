"""Export pre-trained Phase 6 models and OOD gate as a saved joblib artifact."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.models.dataset import load_models_config
from src.models.ood import fit_ood_gate
from src.models.uncertainty import (
    fit_heteroscedastic_lgbm,
    predict_heteroscedastic_lgbm,
    split_conformal_intervals,
)


def export_inference_bundle(
    api_config_path: Path | str = "configs/api.yaml",
) -> Path:
    """Train once offline and serialize model, conformal quantile, and OOD gate."""
    import yaml

    with Path(api_config_path).open("r", encoding="utf-8") as f:
        api_cfg = yaml.safe_load(f)
    config_path = api_cfg["paths"]["models_config"]
    bundle_path = api_cfg["paths"]["inference_bundle"]
    cfg = load_models_config(config_path)
    paths = cfg["paths"]
    unc_cfg = cfg["uncertainty"]
    seed = int(cfg["seed"])
    min_sigma = float(unc_cfg["min_sigma"])
    alpha = float(unc_cfg["conformal_alpha"])

    df = pd.read_parquet(paths["dataset_path"])
    num_cols = [*cfg["features"]["numeric_columns"], "aw_twin"]
    cat_cols = list(cfg["features"]["categorical_columns"])
    lgbm_params = dict(cfg["lightgbm"])

    # Compute conformal quantile using scenario-grouped split
    gss = GroupShuffleSplit(n_splits=1, test_size=float(unc_cfg["cal_fraction"]), random_state=seed)
    prop_i, cal_i = next(gss.split(df, df["aw_true"], groups=df["scenario_id"]))
    prop_df = df.iloc[prop_i]
    cal_df = df.iloc[cal_i]

    cal_mean_p, cal_var_p = fit_heteroscedastic_lgbm(
        prop_df, num_cols, cat_cols, lgbm_params, min_sigma=min_sigma
    )
    mu_cal, sig_cal = predict_heteroscedastic_lgbm(
        cal_mean_p, cal_var_p, cal_df, num_cols, cat_cols, min_sigma=min_sigma
    )
    _, _, conformal_q = split_conformal_intervals(
        y_cal_true=cal_df["aw_true"].to_numpy(),
        y_cal_pred=cal_df["aw_twin"].to_numpy() + mu_cal,
        sigma_cal=sig_cal,
        y_test_pred=cal_df["aw_twin"].to_numpy() + mu_cal,
        sigma_test=sig_cal,
        alpha=alpha,
        min_sigma=min_sigma,
    )

    # Fit final inference model & OOD gate on full dataset
    mean_pipe, var_pipe = fit_heteroscedastic_lgbm(
        df, num_cols, cat_cols, lgbm_params, min_sigma=min_sigma
    )
    ood_gate = fit_ood_gate(
        df, list(cfg["features"]["numeric_columns"]), cfg["ood_gate"], seed=seed
    )

    out_path = Path(bundle_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "mean_pipe": mean_pipe,
            "var_pipe": var_pipe,
            "conformal_q": float(conformal_q),
            "ood_gate": ood_gate,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "min_sigma": min_sigma,
        },
        out_path,
    )
    return out_path


if __name__ == "__main__":
    p = export_inference_bundle()
    print("Exported inference bundle to", p)

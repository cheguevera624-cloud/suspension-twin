"""Learning curves across training scenario fractions (10% to 100%)."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from src.models.comfort_model import build_lgbm_pipeline
from src.models.dataset import load_models_config


def compute_and_plot_learning_curves(
    config_path: Path | str = "configs/models.yaml",
    fractions: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 1.00),
    plot_path: Path | str = "plots/learning_curves.png",
) -> pd.DataFrame:
    """Evaluate baseline vs hybrid MAE/RMSE as training scenario count grows."""
    cfg = load_models_config(config_path)
    seed = int(cfg["seed"])
    df = pd.read_parquet(cfg["paths"]["dataset_path"])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, df["aw_true"], groups=df["scenario_id"]))
    train_pool = df.iloc[tr_idx]
    test_df = df.iloc[te_idx]

    num_cols = list(cfg["features"]["numeric_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])
    base_feats = num_cols + cat_cols
    hyb_num = [*num_cols, "aw_twin"]
    hyb_feats = hyb_num + cat_cols
    lgbm_params = dict(cfg["lightgbm"])

    unique_train_sids = np.array(sorted(train_pool["scenario_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_train_sids)

    rows = []
    y_test = test_df["aw_true"].to_numpy()

    for frac in fractions:
        n_sids = max(5, int(round(frac * len(unique_train_sids))))
        sub_sids = set(unique_train_sids[:n_sids])
        sub_tr = train_pool[train_pool["scenario_id"].isin(sub_sids)]

        pipe_b = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
        pipe_b.fit(sub_tr[base_feats], sub_tr["aw_true"].to_numpy())
        pred_b = pipe_b.predict(test_df[base_feats])

        pipe_h = build_lgbm_pipeline(hyb_num, cat_cols, lgbm_params)
        pipe_h.fit(sub_tr[hyb_feats], sub_tr["residual_target"].to_numpy())
        pred_h = test_df["aw_twin"].to_numpy() + pipe_h.predict(test_df[hyb_feats])

        rows.append(
            {
                "train_fraction": float(frac),
                "n_train_scenarios": n_sids,
                "n_train_windows": len(sub_tr),
                "baseline_mae": float(mean_absolute_error(y_test, pred_b)),
                "baseline_rmse": float(root_mean_squared_error(y_test, pred_b)),
                "hybrid_mae": float(mean_absolute_error(y_test, pred_h)),
                "hybrid_rmse": float(root_mean_squared_error(y_test, pred_h)),
            }
        )

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(Path(cfg["paths"]["models_dir"]) / "learning_curves.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(lc_df["n_train_scenarios"], lc_df["baseline_mae"], "o-", label="Baseline LGBM MAE", color="tab:orange")
    ax.plot(lc_df["n_train_scenarios"], lc_df["hybrid_mae"], "s-", label="Hybrid Twin+LGBM MAE", color="tab:blue")
    ax.set_title("Learning Curves (Held-Out 20% Scenarios)")
    ax.set_xlabel("Training Scenarios")
    ax.set_ylabel("Test MAE [m/s²]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return lc_df


if __name__ == "__main__":
    print(compute_and_plot_learning_curves().to_string(index=False))

"""Damping setting recommender using upper confidence bound (UCB) of aw."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.comfort.iso2631 import load_comfort_config, weighted_rms
from src.models.dataset import load_models_config
from src.models.ood import OODGate, score_ood_gate
from src.models.uncertainty import predict_heteroscedastic_lgbm
from src.simulator.quarter_car import build_quarter_car_params, simulate_quarter_car
from src.simulator.road import generate_iso8608_profile


def recommend_damping_for_scenarios(
    dataset_df: pd.DataFrame,
    mean_pipe: Any,
    var_pipe: Any,
    conformal_q: float,
    ood_gate: OODGate,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate 3 damping settings per scenario, recommend lowest UCB, and check vs simulator."""
    paths = cfg["paths"]
    rec_cfg = cfg["recommender"]
    damping_options: list[str] = list(rec_cfg["damping_options"])
    n_eval = int(rec_cfg["n_eval_scenarios"])

    with Path(paths["scenarios_config"]).open("r", encoding="utf-8") as f:
        scenarios_cfg = yaml.safe_load(f)
    comfort_cfg = load_comfort_config(paths["comfort_config"])
    wk_cfg = comfort_cfg["wk_filter"]

    raw_meta = pd.read_csv(paths["raw_metadata"]).head(n_eval)
    num_cols = [*cfg["features"]["numeric_columns"], "aw_twin"]
    cat_cols = list(cfg["features"]["categorical_columns"])
    min_sigma = float(cfg["uncertainty"]["min_sigma"])

    sim_cfg = scenarios_cfg["simulation"]
    fs_sim = float(sim_cfg["sample_rate_hz"])
    t_eval = np.arange(0.0, float(sim_cfg["duration_s"]), 1.0 / fs_sim)

    records: list[dict[str, Any]] = []

    for row in raw_meta.itertuples(index=False):
        sid = str(row.scenario_id)
        sc_win = dataset_df[dataset_df["scenario_id"] == sid].iloc[[0]].copy()

        # Ground-truth simulator evaluation across all 3 damping settings
        z_r, z_r_dot = generate_iso8608_profile(
            t=t_eval,
            road_class=str(row.road_class),
            speed_kmh=float(row.speed_kmh),
            road_cfg=scenarios_cfg["road"],
            seed=int(row.seed),
        )
        true_aws: dict[str, float] = {}
        for damp in damping_options:
            params = build_quarter_car_params(
                vehicle_cfg=scenarios_cfg["vehicle"],
                sprung_mass_kg=float(row.sprung_mass_kg),
                damping_setting=damp,
            )
            sim_df = simulate_quarter_car(t_eval, z_r, z_r_dot, params, sim_cfg["solver"])
            true_aws[damp] = weighted_rms(sim_df["body_acc_m_s2"].to_numpy(), fs_sim, wk_cfg)
        true_best = min(true_aws, key=lambda d: true_aws[d])

        # Model UCB evaluation across all 3 damping settings
        cand_rows = pd.concat([sc_win.assign(damping_setting=d) for d in damping_options], ignore_index=True)
        mu_res, sigma = predict_heteroscedastic_lgbm(
            mean_pipe, var_pipe, cand_rows, num_cols, cat_cols, min_sigma=min_sigma
        )
        aw_pred = cand_rows["aw_twin"].to_numpy() + mu_res
        half_w = float(conformal_q) * sigma
        ucb = aw_pred + half_w
        lcb = aw_pred - half_w
        ood_res = score_ood_gate(ood_gate, cand_rows)

        best_idx = int(np.argmin(ucb))
        rec_damp = damping_options[best_idx]

        records.append(
            {
                "scenario_id": sid,
                "road_class": str(row.road_class),
                "speed_kmh": float(row.speed_kmh),
                "recommended_damping": rec_damp,
                "true_best_damping": true_best,
                "correct": rec_damp == true_best,
                "rec_aw_pred": float(aw_pred[best_idx]),
                "rec_ci_lower": float(lcb[best_idx]),
                "rec_ci_upper": float(ucb[best_idx]),
                "rec_supported": bool(ood_res["supported"].iloc[best_idx]),
                "aw_true_soft": true_aws["soft"],
                "aw_true_medium": true_aws["medium"],
                "aw_true_firm": true_aws["firm"],
            }
        )

    out_df = pd.DataFrame(records)
    out_df.to_parquet(cfg["phase6_paths"]["recommender_path"], index=False)
    return out_df

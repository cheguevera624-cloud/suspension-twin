"""Uncertainty quantification: heteroscedastic LightGBM, 1D-CNN ensemble, and conformal prediction."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.comfort_model import build_lgbm_pipeline


class ResidualCNN1D(nn.Module):
    """Multi-scale dilated TCN/1D-CNN fusing windowed signals with tabular features."""

    def __init__(self, n_channels: int, n_tabular: int, hidden: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, hidden, kernel_size=5, padding=2, dilation=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(),
            nn.Conv1d(hidden * 2, hidden * 2, kernel_size=5, padding=8, dilation=4),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.tab_net = nn.Sequential(
            nn.Linear(n_tabular, hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden * 2 + hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_sig: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        sig_feat = self.conv(x_sig).squeeze(-1)
        tab_feat = self.tab_net(x_tab)
        return self.head(torch.cat([sig_feat, tab_feat], dim=-1)).squeeze(-1)


def extract_window_tensors(
    df: pd.DataFrame,
    fused_dir: Path | str,
    signal_channels: list[str],
    expected_seq_len: int,
) -> np.ndarray:
    """Extract ``(N, C, L)`` signal tensors for every row in ``df``."""
    fused_path = Path(fused_dir)
    cache: dict[str, pd.DataFrame] = {}
    n_rows = len(df)
    n_ch = len(signal_channels)
    tensors = np.zeros((n_rows, n_ch, expected_seq_len), dtype=np.float32)

    for idx, row in enumerate(df.itertuples(index=False)):
        sid = str(row.scenario_id)
        if sid not in cache:
            cache[sid] = pd.read_parquet(fused_path / f"{sid}.parquet")
        f_df = cache[sid]
        win = f_df[(f_df["time_s"] >= float(row.t_start_s)) & (f_df["time_s"] < float(row.t_end_s))]
        arr = win[signal_channels].to_numpy(dtype=np.float32).T
        if arr.shape[1] >= expected_seq_len:
            tensors[idx] = arr[:, :expected_seq_len]
        else:
            tensors[idx, :, : arr.shape[1]] = arr

    return tensors


def _train_single_cnn(
    X_sig_tr: np.ndarray,
    X_tab_tr: np.ndarray,
    y_tr: np.ndarray,
    X_sig_eval_list: list[np.ndarray],
    X_tab_eval_list: list[np.ndarray],
    cnn_cfg: dict[str, Any],
    seed: int,
) -> list[np.ndarray]:
    """Train one deterministic 1D-CNN model and predict on evaluation sets."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ResidualCNN1D(
        n_channels=X_sig_tr.shape[1],
        n_tabular=X_tab_tr.shape[1],
        hidden=int(cnn_cfg["hidden_channels"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cnn_cfg["learning_rate"]))
    loss_fn = nn.MSELoss()

    ds = TensorDataset(
        torch.from_numpy(X_sig_tr),
        torch.from_numpy(X_tab_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=int(cnn_cfg["batch_size"]), shuffle=True, generator=gen)

    model.train()
    for _ in range(int(cnn_cfg["epochs"])):
        for b_sig, b_tab, b_y in loader:
            optimizer.zero_grad()
            pred = model(b_sig, b_tab)
            loss = loss_fn(pred, b_y)
            loss.backward()
            optimizer.step()

    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for xs, xt in zip(X_sig_eval_list, X_tab_eval_list):
            p = model(torch.from_numpy(xs), torch.from_numpy(xt)).numpy()
            preds.append(p)
    return preds


def run_cnn_ensemble(
    X_sig_tr: np.ndarray,
    X_tab_tr: np.ndarray,
    y_res_tr: np.ndarray,
    X_sig_eval_list: list[np.ndarray],
    X_tab_eval_list: list[np.ndarray],
    cnn_cfg: dict[str, Any],
    base_seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Train an ensemble of 1D-CNNs and return (mean_preds, epistemic_stds)."""
    sig_mean = X_sig_tr.mean(axis=(0, 2), keepdims=True)
    sig_std = np.maximum(X_sig_tr.std(axis=(0, 2), keepdims=True), 1e-6)
    X_sig_tr_n = ((X_sig_tr - sig_mean) / sig_std).astype(np.float32)
    X_sig_eval_n = [((x - sig_mean) / sig_std).astype(np.float32) for x in X_sig_eval_list]

    scaler = StandardScaler()
    X_tab_tr_n = scaler.fit_transform(X_tab_tr).astype(np.float32)
    X_tab_eval_n = [scaler.transform(x).astype(np.float32) for x in X_tab_eval_list]

    n_models = int(cnn_cfg["n_models"])
    all_preds: list[list[np.ndarray]] = [[] for _ in X_sig_eval_list]

    for m in range(n_models):
        preds_m = _train_single_cnn(
            X_sig_tr_n,
            X_tab_tr_n,
            y_res_tr,
            X_sig_eval_n,
            X_tab_eval_n,
            cnn_cfg,
            seed=base_seed + m,
        )
        for j, p in enumerate(preds_m):
            all_preds[j].append(p)

    means = [np.mean(np.stack(p_list, axis=0), axis=0) for p_list in all_preds]
    stds = [np.std(np.stack(p_list, axis=0), axis=0) for p_list in all_preds]
    return means, stds


def fit_heteroscedastic_lgbm(
    train_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    lgbm_params: dict[str, Any],
    min_sigma: float,
) -> tuple[Any, Any]:
    """Fit mean LightGBM and log-variance LightGBM on inner-CV residuals."""
    features = num_cols + cat_cols
    y_res = train_df["residual_target"].to_numpy()
    groups = train_df["scenario_id"].to_numpy()

    # Inner GroupKFold OOF residuals to estimate unbiased aleatoric variance
    n_inner = min(3, int(train_df["scenario_id"].nunique()))
    oof_res_sq = np.zeros(len(train_df), dtype=float)
    gkf = GroupKFold(n_splits=n_inner)
    for tr_i, va_i in gkf.split(train_df, y_res, groups=groups):
        p_mean = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
        p_mean.fit(train_df.iloc[tr_i][features], y_res[tr_i])
        err = y_res[va_i] - p_mean.predict(train_df.iloc[va_i][features])
        oof_res_sq[va_i] = np.maximum(err**2, min_sigma**2)

    mean_pipe = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
    mean_pipe.fit(train_df[features], y_res)

    var_pipe = build_lgbm_pipeline(num_cols, cat_cols, lgbm_params)
    var_pipe.fit(train_df[features], np.log(oof_res_sq))
    return mean_pipe, var_pipe


def predict_heteroscedastic_lgbm(
    mean_pipe: Any,
    var_pipe: Any,
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    min_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict residual mean and aleatoric std dev."""
    features = num_cols + cat_cols
    mu = mean_pipe.predict(df[features])
    log_var = var_pipe.predict(df[features])
    sigma = np.maximum(np.sqrt(np.exp(np.clip(log_var, -20.0, 10.0))), float(min_sigma))
    return mu, sigma


def split_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    sigma_cal: np.ndarray,
    y_test_pred: np.ndarray,
    sigma_test: np.ndarray,
    alpha: float,
    min_sigma: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute finite-sample split-conformal prediction intervals."""
    denom_cal = np.maximum(sigma_cal, float(min_sigma))
    scores = np.abs(y_cal_true - y_cal_pred) / denom_cal
    n_cal = len(scores)
    level = min(1.0, (1.0 - float(alpha)) * (1.0 + 1.0 / max(n_cal, 1)))
    q = float(np.quantile(scores, level))

    half_width = q * np.maximum(sigma_test, float(min_sigma))
    return y_test_pred - half_width, y_test_pred + half_width, q


def encode_tabular_for_cnn(
    train_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Encode categorical + numeric columns into float32 arrays using training fit only."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_tr = enc.fit_transform(train_df[cat_cols])
    X_tr = np.hstack([train_df[num_cols].to_numpy(dtype=np.float32), cat_tr.astype(np.float32)])
    eval_list = []
    for edf in eval_dfs:
        cat_e = enc.transform(edf[cat_cols])
        eval_list.append(
            np.hstack([edf[num_cols].to_numpy(dtype=np.float32), cat_e.astype(np.float32)])
        )
    return X_tr, eval_list

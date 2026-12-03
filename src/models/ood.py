"""Out-of-distribution (OOD) and supported-region gate."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class OODGate:
    """Fitted OOD detector combining Mahalanobis, Isolation Forest, and NIS rules."""

    scaler: StandardScaler
    mean_vec: np.ndarray
    inv_cov: np.ndarray
    maha_threshold: float
    iforest: IsolationForest
    feature_cols: list[str]
    max_mean_nis: float
    min_pct_nis_in_bounds: float


def _mahalanobis_distances(X: np.ndarray, mean_vec: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    diff = X - mean_vec
    sq = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    return np.sqrt(np.maximum(sq, 0.0))


def fit_ood_gate(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    ood_cfg: dict[str, Any],
    seed: int,
) -> OODGate:
    """Fit Mahalanobis distance threshold and Isolation Forest on training windows."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=float))

    mean_vec = np.mean(X_tr, axis=0)
    cov = np.cov(X_tr, rowvar=False) + float(ood_cfg["cov_reg"]) * np.eye(X_tr.shape[1])
    inv_cov = np.linalg.inv(cov)

    d_tr = _mahalanobis_distances(X_tr, mean_vec, inv_cov)
    maha_threshold = float(np.quantile(d_tr, float(ood_cfg["mahalanobis_quantile"])))

    iforest = IsolationForest(
        contamination=float(ood_cfg["isolation_forest_contamination"]),
        random_state=seed,
    )
    iforest.fit(X_tr)

    return OODGate(
        scaler=scaler,
        mean_vec=mean_vec,
        inv_cov=inv_cov,
        maha_threshold=maha_threshold,
        iforest=iforest,
        feature_cols=list(feature_cols),
        max_mean_nis=float(ood_cfg["max_mean_nis"]),
        min_pct_nis_in_bounds=float(ood_cfg["min_pct_nis_in_bounds"]),
    )


def score_ood_gate(gate: OODGate, df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate Mahalanobis, Isolation Forest, NIS consistency, and ``supported`` flag."""
    X = gate.scaler.transform(df[gate.feature_cols].to_numpy(dtype=float))
    maha_dist = _mahalanobis_distances(X, gate.mean_vec, gate.inv_cov)
    iforest_inlier = gate.iforest.predict(X) == 1

    if "mean_nis" in df.columns and "pct_nis_in_bounds" in df.columns:
        mean_nis = df["mean_nis"].to_numpy(dtype=float)
        pct_nis = df["pct_nis_in_bounds"].to_numpy(dtype=float)
        nis_ok = (
            np.isfinite(mean_nis)
            & (mean_nis <= gate.max_mean_nis)
            & (pct_nis >= gate.min_pct_nis_in_bounds)
        )
    else:
        nis_ok = np.ones(len(df), dtype=bool)

    supported = (maha_dist <= gate.maha_threshold) & iforest_inlier & nis_ok

    return pd.DataFrame(
        {
            "maha_dist": maha_dist,
            "maha_ok": maha_dist <= gate.maha_threshold,
            "iforest_inlier": iforest_inlier,
            "nis_ok": nis_ok,
            "supported": supported,
        }
    )

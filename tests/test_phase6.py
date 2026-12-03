"""Unit tests for Phase 6 uncertainty, 1D-CNN ensemble, conformal, and OOD gate."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.dataset import load_models_config
from src.models.uncertainty import run_cnn_ensemble

MODELS_CFG_PATH = Path("configs/models.yaml")


def test_cnn_ensemble_deterministic_with_seed() -> None:
    """Verify 1D-CNN ensemble produces identical outputs for the same seed."""
    cfg = load_models_config(MODELS_CFG_PATH)
    cnn_cfg = dict(cfg["uncertainty"]["cnn_ensemble"])
    cnn_cfg["n_models"] = 2
    cnn_cfg["epochs"] = 3

    rng = np.random.default_rng(42)
    X_sig_tr = rng.normal(size=(32, 4, 400)).astype(np.float32)
    X_tab_tr = rng.normal(size=(32, 15)).astype(np.float32)
    y_tr = rng.normal(size=32).astype(np.float32)
    X_sig_te = rng.normal(size=(10, 4, 400)).astype(np.float32)
    X_tab_te = rng.normal(size=(10, 15)).astype(np.float32)

    m1, s1 = run_cnn_ensemble(X_sig_tr, X_tab_tr, y_tr, [X_sig_te], [X_tab_te], cnn_cfg, base_seed=42)
    m2, s2 = run_cnn_ensemble(X_sig_tr, X_tab_tr, y_tr, [X_sig_te], [X_tab_te], cnn_cfg, base_seed=42)

    assert np.allclose(m1[0], m2[0])
    assert np.allclose(s1[0], s2[0])


def test_phase6_outputs_coverage_ood_and_no_leakage() -> None:
    """Verify no scenario leakage, 85-95% CV conformal coverage, and stress OOD > CV OOD."""
    cfg = load_models_config(MODELS_CFG_PATH)
    oof_path = Path(cfg["phase6_paths"]["oof_uncertainty_path"])
    stress_path = Path(cfg["phase6_paths"]["stress_uncertainty_path"])
    assert oof_path.exists() and stress_path.exists(), "Run phase6_runner before running Phase 6 checks."

    oof_df = pd.read_parquet(oof_path)
    stress_df = pd.read_parquet(stress_path)

    # Overlapping windows of the same scenario stay in the same fold
    assert (oof_df.groupby("scenario_id")["fold"].nunique() == 1).all()

    # Conformal coverage within 85-95% for CV
    cv_cov = float(oof_df["covered_90"].mean())
    assert 0.85 <= cv_cov <= 0.95, f"CV coverage {cv_cov:.3f} outside [0.85, 0.95]"

    # Stress unsupported rate > CV unsupported rate
    cv_unsup = float((~oof_df["supported"].to_numpy(dtype=bool)).mean())
    stress_unsup = float((~stress_df["supported"].to_numpy(dtype=bool)).mean())
    assert stress_unsup > cv_unsup, f"Expected stress OOD {stress_unsup:.3f} > CV OOD {cv_unsup:.3f}"

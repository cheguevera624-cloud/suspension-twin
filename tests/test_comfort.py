"""Unit tests for Phase 4 ISO 2631-1 Wk filter and comfort metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from src.comfort.iso2631 import (
    comfort_class,
    crest_factor,
    design_wk_filter,
    load_comfort_config,
    mtvv,
    vdv,
    weighted_rms,
)

COMFORT_CFG_PATH = Path("configs/comfort.yaml")


def test_wk_sine_1hz_and_10hz_within_5_percent() -> None:
    """1 Hz and 10 Hz unit-RMS sines give aw within 5% of ISO 2631-1 table gains."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]
    table = cfg["iso2631_wk_reference_table"]
    freqs = table["frequencies_hz"]
    gains = table["gains"]
    gain_1hz = gains[freqs.index(1.0)]
    gain_10hz = gains[freqs.index(10.0)]

    fs = 1000.0
    t = np.arange(0.0, 20.0, 1.0 / fs)
    # Skip first 5 s transient when measuring steady-state RMS
    s_1hz = np.sqrt(2.0) * np.sin(2.0 * np.pi * 1.0 * t)
    s_10hz = np.sqrt(2.0) * np.sin(2.0 * np.pi * 10.0 * t)

    sos = design_wk_filter(fs, wk_cfg)
    y_1 = signal.sosfilt(sos, s_1hz)[int(5.0 * fs) :]
    y_10 = signal.sosfilt(sos, s_10hz)[int(5.0 * fs) :]

    aw_1 = float(np.sqrt(np.mean(y_1**2)))
    aw_10 = float(np.sqrt(np.mean(y_10**2)))

    assert abs(aw_1 - gain_1hz) / gain_1hz < 0.05
    assert abs(aw_10 - gain_10hz) / gain_10hz < 0.05


def test_wk_magnitude_response_matches_iso_table() -> None:
    """Wk digital filter magnitude matches ISO 1/3-octave table within tolerance."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]
    table = cfg["iso2631_wk_reference_table"]
    freqs = np.array(table["frequencies_hz"], dtype=float)
    expected_gains = np.array(table["gains"], dtype=float)

    fs = 1000.0
    sos = design_wk_filter(fs, wk_cfg)
    _, h = signal.sosfreqz(sos, worN=freqs, fs=fs)
    mag = np.abs(h)

    rel_err = np.abs(mag - expected_gains) / expected_gains
    assert np.all(rel_err < 0.05)


def test_out_of_band_energy_near_zero_aw() -> None:
    """Signals with energy only < 0.1 Hz or > 100 Hz give near-zero aw."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]
    fs = 1000.0
    t = np.arange(0.0, 30.0, 1.0 / fs)

    low_sig = np.sqrt(2.0) * np.sin(2.0 * np.pi * 0.05 * t)
    high_sig = np.sqrt(2.0) * np.sin(2.0 * np.pi * 250.0 * t)

    assert weighted_rms(low_sig, fs, wk_cfg) < 0.05
    assert weighted_rms(high_sig, fs, wk_cfg) < 0.05


def test_vdv_constant_sine_matches_analytical() -> None:
    """VDV of a constant-amplitude sine matches analytical (1.5 * T)^0.25 * aw."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]
    fs = 1000.0
    duration_s = 20.0
    t = np.arange(0.0, duration_s, 1.0 / fs)
    # Use 8 Hz where Wk gain is ~1.036
    x = np.sqrt(2.0) * np.sin(2.0 * np.pi * 8.0 * t)

    aw_val = weighted_rms(x, fs, wk_cfg)
    vdv_val = vdv(x, fs, wk_cfg)
    analytical = aw_val * ((1.5 * duration_s) ** 0.25)

    assert abs(vdv_val - analytical) / analytical < 0.03


def test_sampling_rate_independence_1000hz_vs_200hz() -> None:
    """Same band-limited signal at 1000 Hz and 200 Hz yields similar aw."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]

    t_1000 = np.arange(0.0, 10.0, 1.0 / 1000.0)
    t_200 = np.arange(0.0, 10.0, 1.0 / 200.0)

    def sig(t: np.ndarray) -> np.ndarray:
        return 1.2 * np.sin(2.0 * np.pi * 2.5 * t) + 0.8 * np.cos(2.0 * np.pi * 11.0 * t)

    aw_1000 = weighted_rms(sig(t_1000), 1000.0, wk_cfg)
    aw_200 = weighted_rms(sig(t_200), 200.0, wk_cfg)

    assert abs(aw_1000 - aw_200) / aw_1000 < 0.03
    assert crest_factor(sig(t_1000), 1000.0, wk_cfg) > 1.0
    assert mtvv(sig(t_1000), 1000.0, wk_cfg, window_s=1.0) >= aw_1000 * 0.9
    assert comfort_class(0.2, cfg["comfort_thresholds_m_s2"]) == "not uncomfortable"


def test_higher_road_class_gives_higher_aw() -> None:
    """Rougher ISO 8608 road classes produce higher mean aw."""
    cfg = load_comfort_config(COMFORT_CFG_PATH)
    wk_cfg = cfg["wk_filter"]
    raw_meta = pd.read_csv(cfg["paths"]["raw_metadata"])

    mean_aw_by_class: dict[str, float] = {}
    for rc in ["A", "C", "E"]:
        sub = raw_meta[raw_meta["road_class"] == rc].head(5)
        aws = []
        for row in sub.itertuples(index=False):
            df = pd.read_parquet(row.parquet_path)
            t = df["time_s"].to_numpy()
            fs = 1.0 / float(t[1] - t[0])
            aws.append(weighted_rms(df["body_acc_m_s2"].to_numpy(), fs, wk_cfg))
        mean_aw_by_class[rc] = float(np.mean(aws))

    assert mean_aw_by_class["A"] < mean_aw_by_class["C"] < mean_aw_by_class["E"]

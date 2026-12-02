"""ISO 2631-1 ride comfort metrics and Wk frequency weighting."""

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import signal


def load_comfort_config(config_path: Path | str = "configs/comfort.yaml") -> dict[str, Any]:
    """Load comfort YAML configuration from disk."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def design_wk_analog(wk_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Build analog zeros, poles, and gain for the ISO 2631-1 Wk weighting filter."""
    w1 = 2.0 * np.pi * float(wk_cfg["f1_hz"])
    q1 = float(wk_cfg["q1"])
    w2 = 2.0 * np.pi * float(wk_cfg["f2_hz"])
    q2 = float(wk_cfg["q2"])
    w3 = 2.0 * np.pi * float(wk_cfg["f3_hz"])
    w4 = 2.0 * np.pi * float(wk_cfg["f4_hz"])
    q4 = float(wk_cfg["q4"])
    w5 = 2.0 * np.pi * float(wk_cfg["f5_hz"])
    q5 = float(wk_cfg["q5"])
    w6 = 2.0 * np.pi * float(wk_cfg["f6_hz"])
    q6 = float(wk_cfg["q6"])

    zeros = np.concatenate(
        [
            np.array([0.0, 0.0]),
            np.array([-w3]),
            np.roots([1.0, w5 / q5, w5**2]),
        ]
    )
    poles = np.concatenate(
        [
            np.roots([1.0, w1 / q1, w1**2]),
            np.roots([1.0, w2 / q2, w2**2]),
            np.roots([1.0, w4 / q4, w4**2]),
            np.roots([1.0, w6 / q6, w6**2]),
        ]
    )
    gain = (w2**2) * (w4**2 / w3)
    return zeros, poles, float(gain)


def design_wk_filter(fs: float, wk_cfg: dict[str, Any]) -> np.ndarray:
    """Discretize the ISO 2631-1 Wk filter for sampling rate ``fs`` [Hz] as SOS."""
    zeros, poles, gain = design_wk_analog(wk_cfg)
    z, p, k = signal.bilinear_zpk(zeros, poles, gain, fs=float(fs))
    return signal.zpk2sos(z, p, k)


def apply_wk_filter(
    accel: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    min_valid_samples: int = 10,
) -> tuple[np.ndarray, float]:
    """Apply Wk weighting on contiguous valid (non-NaN) segments.

    Returns
    -------
    tuple[np.ndarray, float]
        Weighted acceleration array (with NaNs preserved) and fraction of valid samples.
    """
    arr = np.asarray(accel, dtype=float)
    n = len(arr)
    if n == 0:
        return arr.copy(), 0.0

    valid = np.isfinite(arr)
    valid_fraction = float(valid.mean())
    if not valid.any():
        return np.full(n, np.nan, dtype=float), 0.0

    sos = design_wk_filter(fs, wk_cfg)
    out = np.full(n, np.nan, dtype=float)

    padded = np.concatenate([[False], valid, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    for start, end in zip(starts, ends):
        if (end - start) < min_valid_samples:
            continue
        seg = arr[start:end]
        out[start:end] = signal.sosfilt(sos, seg)

    return out, valid_fraction


def weighted_rms(
    accel: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    min_valid_samples: int = 10,
) -> float:
    """Compute ISO 2631-1 Wk-weighted RMS acceleration ``aw`` [m/s^2]."""
    aw_sig, _ = apply_wk_filter(accel, fs, wk_cfg, min_valid_samples=min_valid_samples)
    valid = aw_sig[np.isfinite(aw_sig)]
    if len(valid) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(valid**2)))


def vdv(
    accel: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    min_valid_samples: int = 10,
) -> float:
    """Compute ISO 2631-1 Vibration Dose Value (VDV) [m/s^1.75]."""
    aw_sig, _ = apply_wk_filter(accel, fs, wk_cfg, min_valid_samples=min_valid_samples)
    valid = aw_sig[np.isfinite(aw_sig)]
    if len(valid) == 0:
        return float("nan")
    return float((np.sum(valid**4) / float(fs)) ** 0.25)


def crest_factor(
    accel: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    min_valid_samples: int = 10,
) -> float:
    """Compute ISO 2631-1 crest factor (peak / RMS of Wk-weighted acceleration)."""
    aw_sig, _ = apply_wk_filter(accel, fs, wk_cfg, min_valid_samples=min_valid_samples)
    valid = aw_sig[np.isfinite(aw_sig)]
    if len(valid) == 0:
        return float("nan")
    rms = float(np.sqrt(np.mean(valid**2)))
    if rms <= 1e-12:
        return 0.0
    return float(np.max(np.abs(valid)) / rms)


def mtvv(
    accel: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    window_s: float = 1.0,
    min_valid_samples: int = 10,
) -> float:
    """Compute Maximum Transient Vibration Value (MTVV) over running ``window_s`` [s]."""
    aw_sig, _ = apply_wk_filter(accel, fs, wk_cfg, min_valid_samples=min_valid_samples)
    win_samples = max(1, int(round(float(window_s) * float(fs))))

    valid = np.isfinite(aw_sig)
    if not valid.any():
        return float("nan")

    padded = np.concatenate([[False], valid, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    max_rms = 0.0
    found = False
    kernel = np.ones(win_samples, dtype=float) / float(win_samples)

    for start, end in zip(starts, ends):
        seg = aw_sig[start:end]
        if len(seg) < win_samples:
            seg_rms = float(np.sqrt(np.mean(seg**2)))
        else:
            running_ms = np.convolve(seg**2, kernel, mode="valid")
            seg_rms = float(np.sqrt(np.max(running_ms)))
        max_rms = max(max_rms, seg_rms)
        found = True

    return max_rms if found else float("nan")


def comfort_class(aw: float, thresholds: dict[str, float]) -> str:
    """Map Wk-weighted RMS acceleration ``aw`` [m/s^2] to ISO 2631-1 comfort category."""
    if np.isnan(aw):
        return "unknown"
    if aw < float(thresholds["not_uncomfortable_max"]):
        return "not uncomfortable"
    if aw < float(thresholds["a_little_uncomfortable_max"]):
        return "a little uncomfortable"
    if aw < float(thresholds["fairly_uncomfortable_max"]):
        return "fairly uncomfortable"
    if aw < float(thresholds["uncomfortable_max"]):
        return "uncomfortable"
    if aw < float(thresholds["very_uncomfortable_max"]):
        return "very uncomfortable"
    return "extremely uncomfortable"


def seat_value(
    seat_acc: np.ndarray,
    floor_acc: np.ndarray,
    fs: float,
    wk_cfg: dict[str, Any],
    min_valid_samples: int = 10,
) -> float:
    """Compute SEAT (%) = 100 * VDV_seat / VDV_floor."""
    vdv_seat = vdv(seat_acc, fs, wk_cfg, min_valid_samples=min_valid_samples)
    vdv_floor = vdv(floor_acc, fs, wk_cfg, min_valid_samples=min_valid_samples)
    if np.isnan(vdv_seat) or np.isnan(vdv_floor) or vdv_floor <= 1e-12:
        return float("nan")
    return float(100.0 * vdv_seat / vdv_floor)

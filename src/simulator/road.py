"""ISO 8608 road profile generator in spatial and time domains."""

from typing import Any

import numpy as np


def generate_iso8608_profile(
    t: np.ndarray,
    road_class: str,
    speed_kmh: float,
    road_cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an ISO 8608 road elevation profile and its time derivative.

    Parameters
    ----------
    t:
        Time array in seconds, shape (N,).
    road_class:
        ISO 8608 road roughness class key (e.g., 'A' through 'E').
    speed_kmh:
        Vehicle forward speed in km/h.
    road_cfg:
        Road configuration dictionary loaded from YAML.
    seed:
        Random seed for harmonic phase generation.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Road vertical displacement ``z_r`` [m] and vertical velocity ``z_r_dot`` [m/s],
        each of shape (N,).
    """
    classes: dict[str, float] = road_cfg["classes"]
    if road_class not in classes:
        raise ValueError(f"Unknown road class '{road_class}'. Expected one of {list(classes.keys())}.")
    if speed_kmh <= 0.0:
        raise ValueError(f"Vehicle speed must be positive, got {speed_kmh} km/h.")

    n_min = float(road_cfg["n_min"])
    n_max = float(road_cfg["n_max"])
    num_freq = int(road_cfg["num_frequencies"])
    n0 = float(road_cfg["n0"])
    w = float(road_cfg["w"])
    gd_n0 = float(classes[road_class])

    n = np.linspace(n_min, n_max, num_freq)
    dn = float(n[1] - n[0])
    gd = gd_n0 * (n / n0) ** (-w)
    amplitudes = np.sqrt(2.0 * gd * dn)

    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=num_freq)

    speed_ms = speed_kmh / 3.6
    omega = 2.0 * np.pi * n * speed_ms
    arg = np.outer(t, omega) + phases

    z_r = np.cos(arg) @ amplitudes
    z_r_dot = -(np.sin(arg) @ (amplitudes * omega))
    return z_r, z_r_dot

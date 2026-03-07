"""Wind shear (power-law) analysis.

Computes the wind shear exponent from dual-height measurements
and extrapolates wind speeds to arbitrary heights.
"""

from __future__ import annotations

import numpy as np


def compute_wind_shear(
    speeds_low: np.ndarray,
    speeds_high: np.ndarray,
    h_low: float,
    h_high: float,
) -> float:
    """Compute power-law wind shear exponent alpha.

    v2/v1 = (h2/h1)^alpha → alpha = ln(v2/v1) / ln(h2/h1)

    Parameters
    ----------
    speeds_low : np.ndarray
        Wind speeds at lower height (m/s).
    speeds_high : np.ndarray
        Wind speeds at upper height (m/s).
    h_low : float
        Lower measurement height (m).
    h_high : float
        Upper measurement height (m).

    Returns
    -------
    float
        Wind shear exponent alpha. Returns IEC default (0.143) if
        insufficient valid data.
    """
    speeds_low = np.asarray(speeds_low, dtype=float)
    speeds_high = np.asarray(speeds_high, dtype=float)

    mask = (speeds_low > 0.5) & (speeds_high > 0.5)
    if np.sum(mask) < 5:
        return 0.143  # IEC default (open terrain)

    ratio = np.mean(speeds_high[mask]) / np.mean(speeds_low[mask])
    if ratio <= 0:
        return 0.143

    alpha = np.log(ratio) / np.log(h_high / h_low)
    return float(np.clip(alpha, 0.0, 0.6))


def extrapolate_speed(
    speed_ref: float,
    h_ref: float,
    h_target: float,
    alpha: float,
) -> float:
    """Extrapolate wind speed to a different height using power law.

    v_target = v_ref * (h_target / h_ref) ^ alpha

    Parameters
    ----------
    speed_ref : float
        Reference wind speed (m/s).
    h_ref : float
        Reference height (m).
    h_target : float
        Target height (m).
    alpha : float
        Wind shear exponent.

    Returns
    -------
    float
        Extrapolated wind speed (m/s).
    """
    return speed_ref * (h_target / h_ref) ** alpha

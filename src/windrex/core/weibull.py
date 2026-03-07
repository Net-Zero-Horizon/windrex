"""Weibull distribution fitting and wind statistics.

Provides MLE-based Weibull fitting, PDF evaluation, and mean wind
power density computation from Weibull parameters.
"""

from __future__ import annotations

from math import gamma

import numpy as np


def fit_weibull(speeds: np.ndarray) -> tuple[float, float]:
    """Fit Weibull distribution to wind speed data using MLE.

    Uses iterative Newton-Raphson for the shape parameter k,
    then computes the scale parameter A analytically.

    Parameters
    ----------
    speeds : np.ndarray
        Wind speed observations (m/s). Values <= 0 are filtered out.

    Returns
    -------
    tuple[float, float]
        (k, A) — shape and scale parameters.
    """
    speeds = np.asarray(speeds, dtype=float)
    speeds = speeds[speeds > 0]
    if len(speeds) < 10:
        return 2.0, float(np.mean(speeds)) if len(speeds) > 0 else 6.0

    n = len(speeds)
    ln_v = np.log(speeds)

    # Iterative MLE (Newton-Raphson for k)
    k = 2.0
    for _ in range(50):
        v_k = speeds ** k
        ln_v_vk = ln_v * v_k
        sum_vk = np.sum(v_k)
        if sum_vk == 0:
            break
        k_new_inv = np.sum(ln_v_vk) / sum_vk - np.sum(ln_v) / n
        if abs(k_new_inv) < 1e-12:
            break
        k_new = 1.0 / k_new_inv
        if k_new <= 0 or not np.isfinite(k_new):
            break
        if abs(k_new - k) < 1e-6:
            k = k_new
            break
        k = k_new

    k = max(0.5, min(k, 10.0))
    A = (np.sum(speeds ** k) / n) ** (1.0 / k)
    return float(k), float(A)


def weibull_pdf(x: np.ndarray, k: float, A: float) -> np.ndarray:
    """Weibull probability density function.

    f(v) = (k/A)(v/A)^(k-1) * exp(-(v/A)^k)

    Parameters
    ----------
    x : np.ndarray
        Wind speed values.
    k : float
        Shape parameter.
    A : float
        Scale parameter.

    Returns
    -------
    np.ndarray
        PDF values.
    """
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    mask = x > 0
    xm = x[mask]
    result[mask] = (k / A) * (xm / A) ** (k - 1) * np.exp(-((xm / A) ** k))
    return result


def weibull_mean_power_density(k: float, A: float, rho: float = 1.225) -> float:
    """Mean wind power density from Weibull parameters.

    P = 0.5 * rho * A^3 * Gamma(1 + 3/k)

    Parameters
    ----------
    k : float
        Shape parameter.
    A : float
        Scale parameter (m/s).
    rho : float
        Air density (kg/m³).

    Returns
    -------
    float
        Mean power density in W/m².
    """
    return 0.5 * rho * A ** 3 * gamma(1.0 + 3.0 / k)

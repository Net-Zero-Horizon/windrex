"""Temporal pattern analysis for wind resources.

Computes diurnal (hour-of-day) and seasonal (month-of-year) mean
wind speed patterns from time-series data.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np


def compute_diurnal_pattern(
    speeds: np.ndarray,
    timestamps: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean wind speed by hour of day.

    Parameters
    ----------
    speeds : np.ndarray
        Hourly wind speeds (m/s).
    timestamps : list[str]
        ISO format timestamps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (hours[0..23], mean_speeds[24]).
    """
    speeds = np.asarray(speeds, dtype=float)
    hours_of_day = np.zeros(len(timestamps), dtype=int)
    for i, ts in enumerate(timestamps):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            hours_of_day[i] = dt.hour
        except (ValueError, AttributeError):
            hours_of_day[i] = i % 24

    hourly_means = np.zeros(24)
    for h in range(24):
        mask = hours_of_day == h
        if np.any(mask):
            hourly_means[h] = np.mean(speeds[mask])

    return np.arange(24), hourly_means


def compute_seasonal_pattern(
    speeds: np.ndarray,
    timestamps: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean wind speed by month.

    Parameters
    ----------
    speeds : np.ndarray
        Hourly wind speeds (m/s).
    timestamps : list[str]
        ISO format timestamps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (months[1..12], mean_speeds[12]).
    """
    speeds = np.asarray(speeds, dtype=float)
    months = np.zeros(len(timestamps), dtype=int)
    for i, ts in enumerate(timestamps):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            months[i] = dt.month
        except (ValueError, AttributeError):
            months[i] = (i // 730) % 12 + 1

    monthly_means = np.zeros(12)
    for m in range(1, 13):
        mask = months == m
        if np.any(mask):
            monthly_means[m - 1] = np.mean(speeds[mask])

    return np.arange(1, 13), monthly_means

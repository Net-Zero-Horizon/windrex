"""Wind rose computation.

Computes directional frequency and mean speed distributions
from wind speed and direction time series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WindRoseData:
    """Wind rose computation results.

    Attributes
    ----------
    sectors : np.ndarray
        Sector center angles in degrees.
    frequencies : np.ndarray
        Fraction of time in each sector (sums to 1).
    mean_speeds : np.ndarray
        Mean speed per sector (m/s).
    """

    sectors: np.ndarray
    frequencies: np.ndarray
    mean_speeds: np.ndarray


def compute_wind_rose(
    speeds: np.ndarray,
    directions: np.ndarray,
    n_sectors: int = 16,
) -> WindRoseData:
    """Compute wind rose from speed and direction arrays.

    Parameters
    ----------
    speeds : np.ndarray
        Wind speeds (m/s).
    directions : np.ndarray
        Wind directions (degrees, meteorological convention).
    n_sectors : int
        Number of directional sectors.

    Returns
    -------
    WindRoseData
        Wind rose with frequencies and mean speeds per sector.
    """
    speeds = np.asarray(speeds, dtype=float)
    directions = np.asarray(directions, dtype=float) % 360.0
    sector_width = 360.0 / n_sectors
    sector_centers = np.arange(n_sectors) * sector_width

    frequencies = np.zeros(n_sectors)
    mean_speeds = np.zeros(n_sectors)

    for i in range(n_sectors):
        center = sector_centers[i]
        lo = (center - sector_width / 2) % 360.0
        hi = (center + sector_width / 2) % 360.0
        if lo < hi:
            mask = (directions >= lo) & (directions < hi)
        else:
            mask = (directions >= lo) | (directions < hi)
        count = np.sum(mask)
        frequencies[i] = count
        if count > 0:
            mean_speeds[i] = np.mean(speeds[mask])

    total = np.sum(frequencies)
    if total > 0:
        frequencies /= total

    return WindRoseData(
        sectors=sector_centers,
        frequencies=frequencies,
        mean_speeds=mean_speeds,
    )

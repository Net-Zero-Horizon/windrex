"""Wind hourly capacity factor computation.

Computes hourly CF time series from wind speed reanalysis data
using turbine power curves and hub-height wind speed extrapolation.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_HOURS_PER_YEAR = 8760
_FEB29_START = 24 * (31 + 28)
_FEB29_END = _FEB29_START + 24

# Default turbine: Vestas V112 3.0 MW
_DEFAULT_WIND_SPEEDS = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
]
_DEFAULT_POWER_CURVE_MW = [
    0, 0, 0, 0.032, 0.16, 0.36, 0.67, 1.08, 1.58, 2.12,
    2.58, 2.85, 2.98, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 0,
]
_DEFAULT_RATED_MW = 3.0


def compute_wind_hourly_cf(
    lat: float,
    lon: float,
    year: int,
    data_source: str = "open_meteo",
    wind_speeds: list[float] | None = None,
    power_curve: list[float] | None = None,
    rated_power_mw: float = _DEFAULT_RATED_MW,
    hub_height: int = 80,
    turbine_key: str | None = None,
) -> np.ndarray:
    """Compute hourly wind capacity factor for a single location.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates (WGS84).
    year : int
        Calendar year for weather data.
    data_source : str
        One of 'open_meteo', 'era5', 'nasa_power', 'era5_atlite'
        (:mod:`windrex.data.sources`). Any other name is a ``ValueError``.
    wind_speeds : list[float] or None
        Power curve wind speeds (m/s).
    power_curve : list[float] or None
        Power curve output (MW).
    rated_power_mw : float
        Turbine rated power (MW).
    hub_height : int
        Hub height in meters.
    turbine_key : str or None
        Turbine key to look up power curve from database.

    Returns
    -------
    np.ndarray
        Hourly capacity factors, shape (8760,), values in [0, 1].
    """
    from windrex.data.sources import fetch_wind

    pc_ws, pc_mw, rated = _resolve_power_curve(
        wind_speeds, power_curve, rated_power_mw, turbine_key,
    )
    ws_hourly = fetch_wind(lat, lon, year, hub_height, data_source)
    if ws_hourly is None:
        logger.warning(
            "Failed to fetch %s wind data for (%.4f, %.4f) year %d, returning zeros.",
            data_source, lat, lon, year,
        )
        return np.zeros(_HOURS_PER_YEAR)

    cf = _wind_speed_to_hourly_cf(ws_hourly, pc_ws, pc_mw, rated)
    return normalize_to_8760(cf)


def _wind_speed_to_hourly_cf(
    ws_hourly: np.ndarray,
    pc_wind_speeds: list[float],
    pc_power_mw: list[float],
    rated_mw: float,
) -> np.ndarray:
    """Convert hourly wind speeds to capacity factors using power curve."""
    if len(pc_wind_speeds) == 0 or len(pc_power_mw) == 0 or rated_mw <= 0:
        return np.zeros(len(ws_hourly))

    ws = np.asarray(ws_hourly, dtype=float)
    power_out = np.interp(ws, pc_wind_speeds, pc_power_mw, left=0.0, right=0.0)
    cf = power_out / rated_mw
    return np.clip(cf, 0.0, 1.0)


def _resolve_power_curve(
    wind_speeds: list[float] | None,
    power_curve: list[float] | None,
    rated_power_mw: float,
    turbine_key: str | None,
) -> tuple[list[float], list[float], float]:
    """Resolve power curve from explicit values or turbine database."""
    if wind_speeds is not None and power_curve is not None and len(wind_speeds) > 0 \
            and len(power_curve) > 0:
        return wind_speeds, power_curve, rated_power_mw

    if turbine_key:
        from windrex.data.turbine_db import load_turbine_database
        turbines = load_turbine_database()
        for t in turbines:
            if t.key == turbine_key:
                return t.wind_speeds, t.power_curve, t.rated_power_mw
        logger.warning("Turbine '%s' not found, using default.", turbine_key)

    return _DEFAULT_WIND_SPEEDS, _DEFAULT_POWER_CURVE_MW, _DEFAULT_RATED_MW


def normalize_to_8760(cf: np.ndarray) -> np.ndarray:
    """Ensure output has exactly 8760 hours (remove Feb 29 for leap years)."""
    n = len(cf)
    if n == _HOURS_PER_YEAR:
        return cf
    if n == 8784:
        return np.concatenate([cf[:_FEB29_START], cf[_FEB29_END:]])
    if n > _HOURS_PER_YEAR:
        return cf[:_HOURS_PER_YEAR]
    padded = np.zeros(_HOURS_PER_YEAR)
    padded[:n] = cf
    return padded

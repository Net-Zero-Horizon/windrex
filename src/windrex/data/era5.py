"""ERA5 wind data via atlite.

Downloads ERA5 reanalysis data using the atlite library and computes
wind capacity factors using atlite's built-in turbine models.

Requires: atlite, xarray, dask (install with ``pip install windrex[era5]``)
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_HOURS_PER_YEAR = 8760
_FEB29_START = 24 * (31 + 28)
_FEB29_END = _FEB29_START + 24


def compute_era5_wind_cf(
    lat: float,
    lon: float,
    year: int,
    turbine_key: Optional[str] = None,
    hub_height: int = 80,
) -> np.ndarray:
    """Download ERA5 via atlite and compute hourly wind capacity factors.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates.
    year : int
        Calendar year.
    turbine_key : str or None
        Atlite turbine key (e.g. 'Vestas_V112_3MW').
    hub_height : int
        Hub height in meters.

    Returns
    -------
    np.ndarray
        Hourly capacity factors, shape (8760,).
    """
    try:
        import atlite
    except ImportError:
        logger.error("atlite is not installed. Install with: pip install windrex[era5]")
        return np.zeros(_HOURS_PER_YEAR)

    tmpdir = Path(tempfile.mkdtemp(prefix="windrex_era5_"))
    cutout_path = tmpdir / "cutout.nc"

    delta = 0.05
    cutout = atlite.Cutout(
        path=cutout_path,
        module="era5",
        x=slice(lon - delta, lon + delta),
        y=slice(lat - delta, lat + delta),
        time=str(year),
    )
    cutout.prepare()

    turbine = turbine_key or "Vestas_V112_3MW"
    cf_ts = cutout.wind(turbine=turbine, capacity_factor_timeseries=True)

    cf_values = cf_ts.values
    if cf_values.ndim == 3:
        cf_hourly = cf_values[:, 0, 0]
    elif cf_values.ndim == 2:
        cf_hourly = cf_values[:, 0]
    else:
        cf_hourly = cf_values

    cf_hourly = np.clip(cf_hourly, 0.0, 1.0)
    return _normalize_to_8760(cf_hourly)


def compute_era5_regional_cf(
    bounds: tuple[float, float, float, float],
    year: int,
    turbine_key: str = "Vestas_V112_3MW",
    hub_height: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean capacity factors over a region using ERA5 + atlite.

    Parameters
    ----------
    bounds : tuple
        (south, west, north, east) in degrees.
    year : int
        Calendar year.
    turbine_key : str
        Atlite turbine key.
    hub_height : int
        Hub height in meters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (mean_cf_2d, lats, lons).
    """
    import atlite

    south, west, north, east = bounds
    tmpdir = Path(tempfile.mkdtemp(prefix="windrex_era5_reg_"))
    cutout_path = tmpdir / "wind_cutout.nc"

    cutout = atlite.Cutout(
        path=cutout_path,
        module="era5",
        x=slice(west, east),
        y=slice(south, north),
        time=str(year),
    )
    cutout.prepare()

    turbine_config = atlite.resource.get_windturbineconfig(turbine_key)
    if hub_height:
        turbine_config["hub_height"] = float(hub_height)

    cf_ts = cutout.wind(turbine=turbine_config, capacity_factor_timeseries=True)
    mean_cf = cf_ts.mean(dim="time").values
    lats = cf_ts.coords["y"].values
    lons = cf_ts.coords["x"].values

    return mean_cf, lats, lons


def _normalize_to_8760(cf: np.ndarray) -> np.ndarray:
    """Ensure output has exactly 8760 hours."""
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

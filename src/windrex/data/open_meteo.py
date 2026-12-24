"""Open-Meteo Historical API wind data fetcher.

Fetches hourly wind speeds at 10m and 100m from the Open-Meteo Historical
Weather API (ERA5 reanalysis), with power-law extrapolation to hub height.
"""

from __future__ import annotations

import logging

import numpy as np

from windrex.core.shear import hourly_shear, speed_at_height

logger = logging.getLogger(__name__)


def fetch_open_meteo_wind(
    lat: float,
    lon: float,
    year: int,
    hub_height: int = 80,
    return_direction: bool = False,
    model: str | None = None,
) -> np.ndarray | tuple | None:
    """Fetch hourly wind speed at hub height from Open-Meteo.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates.
    year : int
        Calendar year.
    hub_height : int
        Target hub height in meters.
    return_direction : bool
        If True, returns (ws_hub, wd_100m, timestamps) tuple.
        If False, returns ws_hub array or None.
    model : str or None
        Weather model: ``"era5"`` for ERA5 alone. None: Open-Meteo's best
        match, which is ERA5 up to 2016 and ECMWF IFS (9 km) from 2017.

    Returns
    -------
    np.ndarray or tuple or None
        Hourly wind speeds at hub height (m/s), or tuple with direction.
    """
    import requests

    url = "https://archive-api.open-meteo.com/v1/archive"
    hourly_vars = "wind_speed_10m,wind_speed_100m"
    if return_direction:
        hourly_vars += ",wind_direction_100m"

    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": hourly_vars,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    if model:
        params["models"] = model

    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        ws10 = np.array(hourly.get("wind_speed_10m", []), dtype=float)
        ws100 = np.array(hourly.get("wind_speed_100m", []), dtype=float)

        if len(ws100) == 0:
            return None

        if len(ws10) == 0:
            ws_hub = ws100
        else:
            ws_hub = speed_at_height(
                ws100, hourly_shear(ws10, ws100, 10.0, 100.0), 100.0, hub_height)

        if not return_direction:
            return ws_hub

        wd = hourly.get("wind_direction_100m")
        wd_arr = np.array(wd, dtype=float) if wd else None
        timestamps = hourly.get("time", [])
        return ws_hub, wd_arr, timestamps

    except Exception as exc:
        logger.debug("Open-Meteo wind fetch failed for (%.2f, %.2f): %s", lat, lon, exc)
        return None

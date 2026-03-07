"""Open-Meteo Historical API wind data fetcher.

Fetches hourly wind speeds at 10m and 100m from the Open-Meteo Historical
Weather API (ERA5 reanalysis), with power-law extrapolation to hub height.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def fetch_open_meteo_wind(
    lat: float,
    lon: float,
    year: int,
    hub_height: int = 80,
    return_direction: bool = False,
) -> "np.ndarray | tuple | None":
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

    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        ws10 = np.array(hourly.get("wind_speed_10m", []), dtype=float)
        ws100 = np.array(hourly.get("wind_speed_100m", []), dtype=float)

        if len(ws100) == 0:
            return None

        if hub_height == 100 or len(ws10) == 0:
            ws_hub = ws100
        else:
            ws10_safe = np.maximum(ws10, 0.01)
            alpha = np.log(np.maximum(ws100, 0.01) / ws10_safe) / np.log(100.0 / 10.0)
            alpha = np.clip(alpha, 0.05, 0.50)
            ws_hub = ws100 * (hub_height / 100.0) ** alpha

        if not return_direction:
            return ws_hub

        wd = hourly.get("wind_direction_100m")
        wd_arr = np.array(wd, dtype=float) if wd else None
        timestamps = hourly.get("time", [])
        return ws_hub, wd_arr, timestamps

    except Exception as exc:
        logger.debug("Open-Meteo wind fetch failed for (%.2f, %.2f): %s", lat, lon, exc)
        return None

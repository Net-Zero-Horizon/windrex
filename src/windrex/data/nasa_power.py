"""NASA POWER API (MERRA-2) wind data fetcher.

Fetches hourly wind speeds at 10m and 50m from the NASA POWER API
(MERRA-2 reanalysis), with power-law extrapolation to hub height.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def fetch_nasa_power_wind(
    lat: float,
    lon: float,
    year: int,
    hub_height: int = 80,
    return_direction: bool = False,
) -> "np.ndarray | tuple | None":
    """Fetch hourly wind speed from NASA POWER API.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates.
    year : int
        Calendar year.
    hub_height : int
        Target hub height in meters.
    return_direction : bool
        If True, returns (ws_hub, wd_50m, timestamps) tuple.

    Returns
    -------
    np.ndarray or tuple or None
        Hourly wind speeds at hub height (m/s).
    """
    import requests

    url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    api_params = "WS10M,WS50M"
    if return_direction:
        api_params += ",WD50M"

    params = {
        "parameters": api_params,
        "community": "RE",
        "longitude": round(lon, 4),
        "latitude": round(lat, 4),
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }

    try:
        resp = requests.get(url, params=params, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        props = data.get("properties", {}).get("parameter", {})
        ws10_dict = props.get("WS10M", {})
        ws50_dict = props.get("WS50M", {})

        valid_keys = [k for k, v in ws50_dict.items() if v != -999]
        ws10 = np.array([ws10_dict.get(k, 0.01) for k in valid_keys], dtype=float)
        ws10[ws10 == -999] = 0.01
        ws50 = np.array([ws50_dict[k] for k in valid_keys], dtype=float)

        if len(ws50) == 0:
            return None

        ws10_safe = np.maximum(ws10[:len(ws50)], 0.01)
        alpha = np.log(np.maximum(ws50, 0.01) / ws10_safe) / np.log(50.0 / 10.0)
        alpha = np.clip(alpha, 0.05, 0.50)
        ws_hub = ws50 * (hub_height / 50.0) ** alpha

        if not return_direction:
            return ws_hub

        wd_dict = props.get("WD50M", {})
        wd_arr = np.array(
            [wd_dict.get(k, 0.0) for k in valid_keys], dtype=float,
        ) if wd_dict else None
        if wd_arr is not None:
            wd_arr[wd_arr == -999] = 0.0

        timestamps = []
        for k in valid_keys:
            try:
                timestamps.append(f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}:00:00")
            except (IndexError, ValueError):
                timestamps.append(k)

        return ws_hub, wd_arr, timestamps

    except Exception as exc:
        logger.debug("NASA POWER wind fetch failed for (%.2f, %.2f): %s", lat, lon, exc)
        return None

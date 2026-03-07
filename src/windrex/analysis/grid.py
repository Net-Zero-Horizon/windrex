"""Grid evaluation and zone generation for wind assessment."""

from __future__ import annotations

import math

import numpy as np


def build_grid(
    bounds: tuple[float, float, float, float],
    resolution: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Build regular lat/lon grid within domain bounds.

    Parameters
    ----------
    bounds : tuple
        (south, west, north, east) in degrees.
    resolution : float
        Grid spacing in degrees.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (lats, lons) — 1D arrays of grid coordinates.
    """
    south, west, north, east = bounds
    lats = np.arange(south + resolution / 2, north, resolution)
    lons = np.arange(west + resolution / 2, east, resolution)
    if len(lats) == 0:
        lats = np.array([(south + north) / 2])
    if len(lons) == 0:
        lons = np.array([(west + east) / 2])
    return lats, lons


def compute_distance_to_grid(
    grid_points: list[dict],
    transmission_lines: list[dict],
    bounds: tuple[float, float, float, float],
) -> list[float]:
    """Compute minimum distance from each grid point to nearest transmission line.

    Parameters
    ----------
    grid_points : list[dict]
        List of dicts with 'lat' and 'lon' keys.
    transmission_lines : list[dict]
        List of line dicts with 'coords' key (list of [lat, lon] pairs).
    bounds : tuple
        (south, west, north, east) for latitude correction.

    Returns
    -------
    list[float]
        Distance in km per grid point.
    """
    n = len(grid_points)
    if not transmission_lines:
        return [0.0] * n

    line_coords = []
    for line in transmission_lines:
        coords = line.get("coords", [])
        for coord in coords:
            line_coords.append((coord[0], coord[1]))

    if not line_coords:
        return [0.0] * n

    south, west, north, east = bounds
    lc = np.array(line_coords)
    km_per_deg_lat = 111.32
    mid_lat = (south + north) / 2
    km_per_deg_lon = 111.32 * math.cos(math.radians(mid_lat))

    pt_lats = np.array([pt["lat"] for pt in grid_points])
    pt_lons = np.array([pt["lon"] for pt in grid_points])

    dy = (pt_lats[:, None] - lc[None, :, 0]) * km_per_deg_lat
    dx = (pt_lons[:, None] - lc[None, :, 1]) * km_per_deg_lon
    dist = np.sqrt(dx ** 2 + dy ** 2)

    return np.min(dist, axis=1).tolist()


def wind_cf_from_speed(
    ws_hourly: np.ndarray,
    pc_wind_speeds: list[float],
    pc_power_mw: list[float],
    rated_mw: float,
) -> float:
    """Compute mean capacity factor from hourly wind speeds and power curve.

    Parameters
    ----------
    ws_hourly : np.ndarray
        Hourly wind speed at hub height (m/s).
    pc_wind_speeds : list[float]
        Power curve wind speeds (m/s).
    pc_power_mw : list[float]
        Power curve output (MW).
    rated_mw : float
        Turbine rated power (MW).

    Returns
    -------
    float
        Mean capacity factor.
    """
    if not pc_wind_speeds or not pc_power_mw or rated_mw <= 0:
        return 0.0

    ws = np.asarray(ws_hourly, dtype=float)
    power_out = np.interp(ws, pc_wind_speeds, pc_power_mw, left=0.0, right=0.0)
    return float(np.nanmean(power_out) / rated_mw)

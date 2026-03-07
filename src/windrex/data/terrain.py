"""Terrain data fetching (elevation and slope).

Provides multiple fallback sources:
1. SRTM/rasterio (local DEM tiles)
2. Open-Meteo Elevation API (fast, reliable)
3. Open-Elevation API (last resort)
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


def fetch_terrain(
    grid_points: list[dict],
    bounds: tuple[float, float, float, float],
    grid_resolution: float = 0.25,
) -> tuple[list[float], list[float]]:
    """Fetch elevation and slope for grid points.

    Tries rasterio/SRTM first, then Open-Meteo Elevation API, then
    Open-Elevation API as last resort.

    Parameters
    ----------
    grid_points : list[dict]
        List of dicts with 'lat' and 'lon' keys.
    bounds : tuple
        (south, west, north, east) in degrees.
    grid_resolution : float
        Grid resolution in degrees (for slope estimation).

    Returns
    -------
    tuple[list[float], list[float]]
        (elevations, slopes) in meters and degrees.
    """
    try:
        return _fetch_terrain_rasterio(grid_points, bounds)
    except Exception as exc:
        logger.debug("Rasterio terrain failed: %s", exc)

    try:
        return _fetch_terrain_open_meteo(grid_points, grid_resolution)
    except Exception as exc:
        logger.debug("Open-Meteo elevation failed: %s", exc)

    try:
        return _fetch_terrain_api(grid_points, grid_resolution)
    except Exception:
        return [0.0] * len(grid_points), [0.0] * len(grid_points)


def _fetch_terrain_rasterio(
    grid_points: list[dict],
    bounds: tuple[float, float, float, float],
) -> tuple[list[float], list[float]]:
    """Fetch terrain using rasterio with SRTM tiles."""
    import tempfile
    from pathlib import Path

    import rasterio

    south, west, north, east = bounds
    tmpdir = Path(tempfile.mkdtemp(prefix="windrex_dem_"))
    dem_path = tmpdir / "dem.tif"

    try:
        import elevation as elev
        elev.clip(bounds=(west, south, east, north), output=str(dem_path))
    except (ImportError, Exception):
        raise RuntimeError("elevation package not available")

    with rasterio.open(dem_path) as src:
        dem_data = src.read(1)
        transform = src.transform

        elevations = []
        for pt in grid_points:
            row, col = rasterio.transform.rowcol(transform, pt["lon"], pt["lat"])
            row = min(max(row, 0), dem_data.shape[0] - 1)
            col = min(max(col, 0), dem_data.shape[1] - 1)
            elevations.append(float(dem_data[row, col]))

        res_x = abs(transform.a)
        mid_lat = (south + north) / 2
        cell_size_m = res_x * 111320 * math.cos(math.radians(mid_lat))

        dy, dx = np.gradient(dem_data.astype(float), cell_size_m)
        slope_rad = np.arctan(np.sqrt(dx ** 2 + dy ** 2))
        slope_deg = np.degrees(slope_rad)

        slopes = []
        for pt in grid_points:
            row, col = rasterio.transform.rowcol(transform, pt["lon"], pt["lat"])
            row = min(max(row, 0), slope_deg.shape[0] - 1)
            col = min(max(col, 0), slope_deg.shape[1] - 1)
            slopes.append(float(slope_deg[row, col]))

    return elevations, slopes


def _fetch_terrain_open_meteo(
    grid_points: list[dict],
    grid_resolution: float,
) -> tuple[list[float], list[float]]:
    """Fetch elevation from Open-Meteo Elevation API."""
    import requests

    elevations: list[float] = []
    batch_size = 100

    for start in range(0, len(grid_points), batch_size):
        batch = grid_points[start:start + batch_size]
        lats = ",".join(f"{pt['lat']:.4f}" for pt in batch)
        lons = ",".join(f"{pt['lon']:.4f}" for pt in batch)

        resp = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={"latitude": lats, "longitude": lons},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        elev_list = data.get("elevation", [])
        if isinstance(elev_list, (int, float)):
            elev_list = [elev_list]
        for e in elev_list:
            elevations.append(float(e) if e is not None else 0.0)

    while len(elevations) < len(grid_points):
        elevations.append(0.0)

    slopes = _slope_from_elevations(grid_points, elevations, grid_resolution)
    return elevations, slopes


def _fetch_terrain_api(
    grid_points: list[dict],
    grid_resolution: float,
) -> tuple[list[float], list[float]]:
    """Fetch elevation from Open-Elevation API as last resort."""
    import requests

    elevations = []
    batch_size = 256

    for start in range(0, len(grid_points), batch_size):
        batch = grid_points[start:start + batch_size]
        locations = "|".join(f"{pt['lat']},{pt['lon']}" for pt in batch)
        try:
            resp = requests.get(
                "https://api.open-elevation.com/api/v1/lookup",
                params={"locations": locations},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            for r in data.get("results", []):
                elevations.append(float(r.get("elevation", 0)))
        except Exception:
            elevations.extend([0.0] * len(batch))

    slopes = _slope_from_elevations(grid_points, elevations, grid_resolution)
    return elevations, slopes


def _slope_from_elevations(
    grid_points: list[dict],
    elevations: list[float],
    grid_resolution: float,
) -> list[float]:
    """Estimate slope from elevation differences between grid neighbours."""
    n = len(grid_points)
    if n <= 1:
        return [0.0] * n

    lats = np.array([pt["lat"] for pt in grid_points])
    lons = np.array([pt["lon"] for pt in grid_points])
    elevs = np.array(elevations)

    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    dist_deg = np.sqrt(dlat ** 2 + dlon ** 2)

    np.fill_diagonal(dist_deg, np.inf)
    neighbour_mask = dist_deg < grid_resolution * 1.5

    elev_diff = np.abs(elevs[:, None] - elevs[None, :])
    elev_diff_masked = np.where(neighbour_mask, elev_diff, 0.0)
    max_elev_diff = np.max(elev_diff_masked, axis=1)

    dist_m = grid_resolution * 111320.0 * np.cos(np.radians(lats))
    dist_m = np.maximum(dist_m, 1.0)

    has_neighbours = np.any(neighbour_mask, axis=1)
    slopes = np.where(
        has_neighbours,
        np.degrees(np.arctan(max_elev_diff / dist_m)),
        0.0,
    )
    return slopes.tolist()

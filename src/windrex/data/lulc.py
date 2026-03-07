"""Land Use / Land Cover data from ESA WorldCover 2021.

Downloads ESA WorldCover 2021 (10m GeoTIFF tiles) and maps LULC class
codes to suitability scores for wind farm siting.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# ESA WorldCover 2021 class codes → default suitability scores
DEFAULT_LULC_SCORES: dict[int, float] = {
    10: 0.1,   # Tree cover
    20: 0.5,   # Shrubland
    30: 0.9,   # Grassland
    40: 0.7,   # Cropland
    50: 0.0,   # Built-up
    60: 0.8,   # Bare / sparse vegetation
    70: 0.0,   # Snow and ice
    80: 0.0,   # Permanent water bodies
    90: 0.2,   # Herbaceous wetland
    95: 0.0,   # Mangroves
    100: 0.1,  # Moss and lichen
}

# Offshore overrides
OFFSHORE_LULC_OVERRIDES: dict[int, float] = {
    80: 1.0,   # Water → suitable for offshore
    10: 0.0,
    50: 0.0,
}


def fetch_lulc(
    grid_points: list[dict],
    bounds: tuple[float, float, float, float],
    scores: dict[int, float] | None = None,
    installation: str = "onshore",
    max_workers: int = 4,
) -> list[float]:
    """Fetch LULC suitability scores for grid points.

    Parameters
    ----------
    grid_points : list[dict]
        List of dicts with 'lat' and 'lon' keys.
    bounds : tuple
        (south, west, north, east) in degrees.
    scores : dict or None
        Custom LULC class → suitability mapping.
    installation : str
        'onshore' or 'offshore'.
    max_workers : int
        Thread pool size for tile downloads.

    Returns
    -------
    list[float]
        Suitability score per grid point.
    """
    if scores is None:
        scores = dict(DEFAULT_LULC_SCORES)

    if installation == "offshore":
        scores = dict(scores)
        scores.update(OFFSHORE_LULC_OVERRIDES)

    default_score = 0.5

    try:
        return _fetch_lulc_worldcover(grid_points, bounds, scores, default_score, max_workers)
    except Exception as exc:
        logger.warning("WorldCover LULC fetch failed: %s", exc)
        return [default_score] * len(grid_points)


def _fetch_lulc_worldcover(
    grid_points: list[dict],
    bounds: tuple[float, float, float, float],
    scores: dict[int, float],
    default_score: float,
    max_workers: int,
) -> list[float]:
    """Download ESA WorldCover tiles and sample at grid points."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import rasterio
    import requests

    south, west, north, east = bounds
    tmpdir = Path(tempfile.mkdtemp(prefix="windrex_lulc_"))

    tile_size = 3
    min_lat = int(math.floor(south / tile_size) * tile_size)
    max_lat = int(math.ceil(north / tile_size) * tile_size)
    min_lon = int(math.floor(west / tile_size) * tile_size)
    max_lon = int(math.ceil(east / tile_size) * tile_size)

    tile_infos = []
    for tile_lat in range(min_lat, max_lat, tile_size):
        for tile_lon in range(min_lon, max_lon, tile_size):
            lat_str = f"N{abs(tile_lat):02d}" if tile_lat >= 0 else f"S{abs(tile_lat):02d}"
            lon_str = f"E{abs(tile_lon):03d}" if tile_lon >= 0 else f"W{abs(tile_lon):03d}"
            tile_name = f"ESA_WorldCover_10m_2021_v200_{lat_str}{lon_str}_Map.tif"
            tile_url = (
                "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
                f"v200/2021/map/{tile_name}"
            )
            tile_path = tmpdir / tile_name
            tile_infos.append((tile_lat, tile_lon, tile_url, tile_path))

    def _download_tile(info):
        tile_lat, tile_lon, url, path = info
        try:
            resp = requests.get(url, timeout=60, stream=True)
            resp.raise_for_status()
            with open(path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            return tile_lat, tile_lon, path, True
        except Exception as exc:
            logger.debug("Could not fetch tile %s: %s", path.name, exc)
            return tile_lat, tile_lon, path, False

    downloaded_tiles = []
    n_workers = min(max_workers, len(tile_infos)) if tile_infos else 1
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_download_tile, info) for info in tile_infos]
        for future in as_completed(futures):
            result = future.result()
            if result[3]:
                downloaded_tiles.append(result)

    lulc_results = [default_score] * len(grid_points)
    for tile_lat, tile_lon, tile_path, _ in downloaded_tiles:
        try:
            with rasterio.open(tile_path) as src:
                for i, pt in enumerate(grid_points):
                    if not (
                        tile_lat <= pt["lat"] < tile_lat + tile_size
                        and tile_lon <= pt["lon"] < tile_lon + tile_size
                    ):
                        continue
                    try:
                        row, col = rasterio.transform.rowcol(
                            src.transform, pt["lon"], pt["lat"],
                        )
                        row = min(max(row, 0), src.height - 1)
                        col = min(max(col, 0), src.width - 1)
                        window = rasterio.windows.Window(col, row, 1, 1)
                        data = src.read(1, window=window)
                        lulc_class = int(data[0, 0])
                        lulc_results[i] = scores.get(lulc_class, default_score)
                    except Exception:
                        pass
        except Exception as exc:
            logger.debug("Could not read tile %s: %s", tile_path.name, exc)

    return lulc_results

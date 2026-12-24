"""ERA5 from the Copernicus Climate Data Store (CDS), through atlite.

Requires ``pip install windrex[era5]`` and a CDS account (``~/.cdsapirc``).

A request to the CDS waits in a queue, and what it costs there is the number of
hourly fields, not the area. :func:`download_era5` therefore makes one request
for the box that holds all the places of a study, and keeps the file; the
places are then read from it.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from windrex.core.shear import speed_at_height

logger = logging.getLogger(__name__)

_STEP = 0.25  # ERA5's grid, degrees
_FEATURES = ("wind",)
_LOCK = threading.Lock()


def era5_directory() -> Path:
    """Where the downloads are kept: ``$WINDREX_ERA5_DIR`` or
    ``~/.cache/windrex/era5``."""
    return Path(os.environ.get("WINDREX_ERA5_DIR")
                or Path.home() / ".cache" / "windrex" / "era5")


def era5_cell(lat: float, lon: float) -> tuple[float, float]:
    """``(lat, lon)`` of the ERA5 grid point nearest to a place."""
    lon = (round(lon / _STEP) * _STEP + 180.0) % 360.0 - 180.0
    return min(round(lat / _STEP) * _STEP, 90.0 - _STEP), lon


def _two_cells(low: float, high: float, last: float) -> tuple[float, float]:
    """The range with at least two grid points: atlite takes the step of a grid
    from its first two."""
    if low < high:
        return low, high
    return (low, high + _STEP) if high < last else (low - _STEP, high)


def _find(box: Sequence[float], year: int, directory: Path) -> Path | None:
    """A kept file of *year* that covers ``(south, west, north, east)``."""
    for path in sorted(directory.glob(f"{year}_*.nc")):
        try:
            s, w, n, e = (float(v) for v in path.stem.split("_")[1:])
        except ValueError:
            continue
        if s <= box[0] and w <= box[1] and n >= box[2] and e >= box[3]:
            return path
    return None


def download_era5(
    points: Iterable[tuple[float, float]], year: int,
    directory: Path | str | None = None,
) -> Path:
    """The file with the ERA5 wind of *year* for all the
    ``(lat, lon)`` *points*: a kept one that covers them, or one new request
    for the box that holds them. A download that was cut goes on where it was.
    """
    try:
        import atlite
    except ImportError as exc:
        raise ImportError("ERA5 from Copernicus needs atlite: "
                          "pip install windrex[era5]") from exc

    cells = [era5_cell(lat, lon) for lat, lon in points]
    if not cells:
        raise ValueError("no places to download ERA5 for")
    lats, lons = zip(*cells)
    box = (min(lats), min(lons), max(lats), max(lons))
    directory = Path(directory) if directory is not None else era5_directory()
    with _LOCK:
        path = _find(box, year, directory)
        if path is None:
            south, north = _two_cells(box[0], box[2], 90.0 - _STEP)
            west, east = _two_cells(box[1], box[3], 180.0 - _STEP)
            box = (south, west, north, east)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (f"{year}_" + "_".join(f"{v:.2f}" for v in box) + ".nc")
            logger.info("ERA5 %d from Copernicus, %d x %d cells: the request may wait "
                        "in its queue", year, round((north - south) / _STEP) + 1,
                        round((east - west) / _STEP) + 1)
        half = _STEP / 2
        cutout = atlite.Cutout(
            path=path, module="era5", time=str(year),
            x=slice(box[1] - half, box[3] + half), y=slice(box[0] - half, box[2] + half))
        cutout.prepare(features=list(_FEATURES))
        cutout.data.close()
    return path


def fetch_era5_wind(
    lat: float, lon: float, year: int, hub_height: float = 80,
    return_direction: bool = False, directory: Path | str | None = None,
):
    """Hourly wind speed at hub height (m/s, UTC) of the ERA5 cell nearest to a
    place, or with *return_direction* the tuple ``(speed, direction,
    timestamps)``, the direction at 100 m."""
    path = download_era5([(lat, lon)], year, directory)
    import xarray as xr

    y, x = era5_cell(lat, lon)
    with _LOCK, xr.open_dataset(path) as data:
        cell = data.sel(y=y, x=x, method="nearest")
        ws100 = cell["wnd100m"].values.astype(float)
        # (undefined in a dead calm, where the speed is zero at any height)
        shear = np.nan_to_num(cell["wnd_shear_exp"].values.astype(float))
        # atlite gives the direction the wind blows to, in radians
        direction = (np.degrees(cell["wnd_azimuth"].values.astype(float)) + 180.0) % 360.0
        stamps = cell.indexes["time"].strftime("%Y-%m-%dT%H:%M").tolist()
    speed = speed_at_height(ws100, shear, 100.0, hub_height)
    return (speed, direction, stamps) if return_direction else speed

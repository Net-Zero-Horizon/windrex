"""The weather sources and what each one's hourly values mean.

=============== ===================================================== =========
name            data                                                  hours
=============== ===================================================== =========
``open_meteo``  Open-Meteo's best match: ERA5 up to 2016, ECMWF IFS   UTC
                (9 km) from 2017
``era5``        ERA5 (0.25 degrees) served by Open-Meteo, no account  UTC
``nasa_power``  NASA POWER (MERRA-2)                                  solar
``era5_atlite`` ERA5 from the Copernicus Climate Data Store through   UTC
                atlite; needs an account (``~/.cdsapirc``)
=============== ===================================================== =========

The wind at best match and at ERA5 can differ a lot in the same year: a profile
of several years that crosses 2016 and 2017 has a step with ``open_meteo`` and
none with ``era5``.
"""

from __future__ import annotations

import math

SOURCES = ("open_meteo", "era5", "nasa_power", "era5_atlite")


def check_source(name: str) -> str:
    """*name* if it is a weather source, else a ``ValueError``."""
    if name not in SOURCES:
        raise ValueError(f"Unknown weather source {name!r}: use one of {', '.join(SOURCES)}.")
    return name


def source_time_zone(source: str, lon: float) -> str:
    """Time zone of a source's hourly values at longitude *lon*.

    NASA POWER answers in local solar time: the fixed offset of the 15 degree
    band of longitude (``Etc/GMT+5`` is UTC-5)."""
    if check_source(source) != "nasa_power":
        return "UTC"
    hours = max(-12, min(12, math.floor((float(lon) + 7.5) / 15.0)))
    return f"Etc/GMT{-hours:+d}" if hours else "UTC"


def fetch_wind(
    lat: float, lon: float, year: int, hub_height: float = 80,
    source: str = "open_meteo", return_direction: bool = False,
):
    """Hourly wind speed at hub height (m/s) of one place and year from
    *source*, or with *return_direction* the tuple ``(speed, direction,
    timestamps)``: direction in degrees the wind comes from (None if the source
    has none) and ISO stamps in the source's own time. None when the download
    failed."""
    check_source(source)
    if source == "nasa_power":
        from .nasa_power import fetch_nasa_power_wind
        return fetch_nasa_power_wind(lat, lon, year, hub_height, return_direction)
    if source == "era5_atlite":
        from .era5 import fetch_era5_wind
        return fetch_era5_wind(lat, lon, year, hub_height, return_direction)
    from .open_meteo import fetch_open_meteo_wind
    if source == "era5":
        return fetch_open_meteo_wind(lat, lon, year, hub_height, return_direction,
                                     model="era5")
    return fetch_open_meteo_wind(lat, lon, year, hub_height, return_direction)

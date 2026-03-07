"""Data fetching modules for wind resource assessment."""

from .open_meteo import fetch_open_meteo_wind
from .nasa_power import fetch_nasa_power_wind
from .turbine_db import load_turbine_database

__all__ = [
    "fetch_open_meteo_wind",
    "fetch_nasa_power_wind",
    "load_turbine_database",
]

"""Configuration dataclasses for WindreX."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TurbineSpec:
    """Technical specification of a wind turbine.

    Parameters
    ----------
    key : str
        Unique identifier (e.g. 'Vestas_V112_3MW').
    name : str
        Display name.
    manufacturer : str
        Manufacturer name.
    rated_power_mw : float
        Rated power in MW.
    rotor_diameter_m : float
        Rotor diameter in meters.
    hub_height_m : float
        Hub height in meters.
    source : str
        Database source ('atlite', 'oedb', 'custom').
    wind_speeds : list[float]
        Power curve wind speed bins (m/s).
    power_curve : list[float]
        Power curve output values (MW).
    """

    key: str = ""
    name: str = ""
    manufacturer: str = ""
    rated_power_mw: float = 3.0
    rotor_diameter_m: float = 112.0
    hub_height_m: float = 80.0
    source: str = "custom"
    wind_speeds: list[float] = field(default_factory=list)
    power_curve: list[float] = field(default_factory=list)


@dataclass
class CriterionConfig:
    """Configuration for a single MCDA criterion.

    Parameters
    ----------
    name : str
        Criterion name (e.g. 'mean_speed', 'slope', 'elevation').
    weight : float
        Manual weight (0-1). Ignored if using entropy/PCA weights.
    is_benefit : bool
        True if higher is better; False if lower is better.
    enabled : bool
        Whether this criterion is active.
    """

    name: str = ""
    weight: float = 1.0
    is_benefit: bool = True
    enabled: bool = True


@dataclass
class MCDAConfig:
    """Configuration for MCDA site suitability analysis.

    Parameters
    ----------
    method : str
        Weighting method: 'entropy', 'pca', 'manual'.
    criteria : list[CriterionConfig]
        List of criterion configurations.
    n_zones : int
        Number of development zones to generate.
    min_zone_area_km2 : float
        Minimum zone area in km².
    """

    method: str = "entropy"
    criteria: list[CriterionConfig] = field(default_factory=list)
    n_zones: int = 5
    min_zone_area_km2: float = 1.0


@dataclass
class WindConfig:
    """Master configuration for wind resource analysis.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        Geographic bounds (lat_min, lon_min, lat_max, lon_max).
    turbine : TurbineSpec
        Turbine specification.
    hub_height_m : float
        Analysis hub height in meters.
    grid_resolution : float
        Grid resolution in degrees.
    data_source : str
        Wind data source: 'open_meteo', 'nasa_power', 'era5'.
    year : int
        Analysis year.
    mcda : MCDAConfig
        MCDA configuration.
    """

    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    turbine: TurbineSpec = field(default_factory=TurbineSpec)
    hub_height_m: float = 80.0
    grid_resolution: float = 0.25
    data_source: str = "open_meteo"
    year: int = 2023
    mcda: MCDAConfig = field(default_factory=MCDAConfig)

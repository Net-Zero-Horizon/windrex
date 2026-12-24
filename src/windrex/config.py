"""Configuration dataclasses for WindreX."""

from __future__ import annotations

from dataclasses import dataclass, field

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

# Offshore: water only
OFFSHORE_LULC_OVERRIDES: dict[int, float] = {
    **dict.fromkeys(DEFAULT_LULC_SCORES, 0.0), 80: 1.0,
}

# MW of wind farm per km² of suitable land or water: the values of PyPSA-Eur
CAPACITY_DENSITY: dict[str, float] = {"onshore": 3.0, "offshore": 2.0}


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
    enabled : bool
        Whether the criterion counts.
    weight : float
        Weight with the manual method (entropy and PCA compute their own).
    direction : str
        'maximize' or 'minimize'.
    """

    enabled: bool = True
    weight: float = 0.2
    direction: str = "maximize"


@dataclass
class MCDAConfig:
    """Configuration for MCDA site suitability analysis.

    Parameters
    ----------
    method : str
        Weighting method: 'manual', 'entropy', 'pca'.
    criteria : dict[str, CriterionConfig]
        The criteria by name: 'capacity_factor', 'slope', 'elevation',
        'lulc_score', 'dist_grid_km'.
    lulc_scores : dict[int, float]
        Suitability (0-1) of each ESA WorldCover class.
    """

    method: str = "manual"
    criteria: dict[str, CriterionConfig] = field(default_factory=lambda: {
        "capacity_factor": CriterionConfig(True, 0.40, "maximize"),
        "slope": CriterionConfig(True, 0.15, "minimize"),
        "elevation": CriterionConfig(True, 0.10, "minimize"),
        "lulc_score": CriterionConfig(True, 0.20, "maximize"),
        "dist_grid_km": CriterionConfig(True, 0.15, "minimize"),
    })
    lulc_scores: dict[int, float] = field(
        default_factory=lambda: dict(DEFAULT_LULC_SCORES))


@dataclass
class WindConfig:
    """Master configuration for wind resource analysis.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        Geographic bounds (south, west, north, east) in degrees.
    turbine : TurbineSpec
        Turbine specification. Without a power curve, the default turbine's.
    hub_height_m : float
        Analysis hub height in meters.
    grid_resolution : float
        Grid resolution in degrees.
    data_source : str
        Weather source (:data:`windrex.data.sources.SOURCES`).
    year : int
        Analysis year.
    mcda : MCDAConfig
        MCDA configuration.
    installation : str
        'onshore' or 'offshore' (only water is suitable).
    min_capacity_factor : float
        A cell below it is not feasible.
    zone_buffer_km : float
        Buffer around the sites of a development zone.
    parallel_workers : int
        Downloads at the same time; 0: one per processor.
    capacity_density : float or None
        MW per km² of suitable land (offshore: of water) that can be installed.
        None: the value of the installation in :data:`CAPACITY_DENSITY`.
    """

    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    turbine: TurbineSpec = field(default_factory=TurbineSpec)
    hub_height_m: float = 80.0
    grid_resolution: float = 0.25
    data_source: str = "open_meteo"
    year: int = 2023
    mcda: MCDAConfig = field(default_factory=MCDAConfig)
    installation: str = "onshore"
    min_capacity_factor: float = 0.25
    zone_buffer_km: float = 5.0
    parallel_workers: int = 0
    capacity_density: float | None = None

    @property
    def effective_capacity_density(self) -> float:
        if self.capacity_density is None:
            return CAPACITY_DENSITY[self.installation]
        return self.capacity_density

    @property
    def effective_workers(self) -> int:
        import os
        return self.parallel_workers if self.parallel_workers > 0 else os.cpu_count() or 4

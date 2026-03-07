"""Result dataclasses for WindreX."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HourlyWindData:
    """Hourly wind data for a grid point.

    Attributes
    ----------
    lat : float
        Latitude.
    lon : float
        Longitude.
    wind_speeds : Any
        np.ndarray of hourly wind speeds (m/s).
    capacity_factors : Any
        np.ndarray of hourly capacity factors.
    mean_speed : float
        Mean wind speed (m/s).
    weibull_k : float
        Weibull shape parameter.
    weibull_a : float
        Weibull scale parameter.
    """

    lat: float = 0.0
    lon: float = 0.0
    wind_speeds: Any = None
    capacity_factors: Any = None
    mean_speed: float = 0.0
    weibull_k: float = 2.0
    weibull_a: float = 6.0


@dataclass
class WindAnalysisSummary:
    """Summary results from a regional wind analysis.

    Attributes
    ----------
    grid_data : list[HourlyWindData]
        Data for each grid point.
    mean_speed : float
        Domain-average mean wind speed (m/s).
    mean_cf : float
        Domain-average capacity factor.
    best_cf : float
        Best grid-point capacity factor.
    best_location : tuple[float, float]
        (lat, lon) of best grid point.
    suitability_scores : Any
        MCDA suitability scores per grid point.
    zones : list[dict]
        Development zone polygons.
    """

    grid_data: list[HourlyWindData] = field(default_factory=list)
    mean_speed: float = 0.0
    mean_cf: float = 0.0
    best_cf: float = 0.0
    best_location: tuple[float, float] = (0.0, 0.0)
    suitability_scores: Any = None
    zones: list[dict] = field(default_factory=list)

    def compute_statistics(self) -> dict:
        """Compute summary statistics."""
        import numpy as np

        cfs = [gd.mean_speed for gd in self.grid_data] if self.grid_data else [0.0]
        return {
            "n_grid_points": len(self.grid_data),
            "mean_speed": self.mean_speed,
            "mean_cf": self.mean_cf,
            "best_cf": self.best_cf,
            "best_location": self.best_location,
            "speed_std": float(np.std(cfs)) if len(cfs) > 1 else 0.0,
            "n_zones": len(self.zones),
        }

    def to_dict(self) -> dict:
        """Convert to dictionary (without large arrays)."""
        return {
            "n_grid_points": len(self.grid_data),
            "mean_speed": self.mean_speed,
            "mean_cf": self.mean_cf,
            "best_cf": self.best_cf,
            "best_location": list(self.best_location),
            "n_zones": len(self.zones),
            "statistics": self.compute_statistics(),
        }

"""Result dataclasses for WindreX."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HourlyWindData:
    """Hourly wind of one grid cell."""

    timestamps: list[str]     # ISO-8601, in the source's own time
    wind_speed: Any           # np.ndarray m/s at hub height
    wind_direction: Any       # np.ndarray degrees the wind comes from, or None


@dataclass
class WindAnalysisSummary:
    """Aggregated results of a regional wind analysis."""

    total_cells: int = 0
    feasible_cells: int = 0        # capacity factor above the minimum
    cf_min: float = 0.0
    cf_max: float = 0.0
    cf_avg: float = 0.0
    mcda_score_min: float = 0.0    # over the feasible cells
    mcda_score_max: float = 0.0
    total_capacity_mw: float = 0.0  # suitable area of the feasible cells x capacity density
    computed_weights: dict[str, float] = field(default_factory=dict)
    results_gdf: Any = None        # GeoDataFrame, one row per cell
    hourly_data: Any = None        # dict[(lat, lon)] -> HourlyWindData

    def compute_statistics(self) -> dict[str, float]:
        """Return summary statistics as a flat dict."""
        return {
            "total_cells": self.total_cells,
            "feasible_cells": self.feasible_cells,
            "cf_min": self.cf_min,
            "cf_max": self.cf_max,
            "cf_avg": self.cf_avg,
            "mcda_score_min": self.mcda_score_min,
            "mcda_score_max": self.mcda_score_max,
            "total_capacity_mw": self.total_capacity_mw,
        }

    def to_dict(self) -> dict:
        """Serialize to dictionary (excludes GeoDataFrame/arrays)."""
        d = self.compute_statistics()
        d["computed_weights"] = dict(self.computed_weights)
        return d

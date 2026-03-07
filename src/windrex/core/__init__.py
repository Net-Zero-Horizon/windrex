"""Core wind resource computation modules."""

from .weibull import fit_weibull, weibull_pdf, weibull_mean_power_density
from .wind_rose import compute_wind_rose, WindRoseData
from .shear import compute_wind_shear, extrapolate_speed
from .temporal import compute_diurnal_pattern, compute_seasonal_pattern
from .wake import jensen_wake_deficit, compute_array_efficiency, compute_spacing_curve

__all__ = [
    "fit_weibull", "weibull_pdf", "weibull_mean_power_density",
    "compute_wind_rose", "WindRoseData",
    "compute_wind_shear", "extrapolate_speed",
    "compute_diurnal_pattern", "compute_seasonal_pattern",
    "jensen_wake_deficit", "compute_array_efficiency", "compute_spacing_curve",
]

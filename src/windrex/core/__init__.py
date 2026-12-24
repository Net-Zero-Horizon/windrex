"""Core wind resource computation modules."""

from .shear import compute_wind_shear, extrapolate_speed, hourly_shear, speed_at_height
from .temporal import compute_diurnal_pattern, compute_seasonal_pattern
from .wake import compute_array_efficiency, compute_spacing_curve, jensen_wake_deficit
from .weibull import fit_weibull, weibull_mean_power_density, weibull_pdf
from .wind_rose import WindRoseData, compute_wind_rose

__all__ = [
    "fit_weibull", "weibull_pdf", "weibull_mean_power_density",
    "compute_wind_rose", "WindRoseData",
    "compute_wind_shear", "extrapolate_speed", "hourly_shear", "speed_at_height",
    "compute_diurnal_pattern", "compute_seasonal_pattern",
    "jensen_wake_deficit", "compute_array_efficiency", "compute_spacing_curve",
]

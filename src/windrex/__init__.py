"""
WindreX — Wind Resource eXchange

A Python library for wind resource assessment, wake modeling, turbine database
management, and capacity factor computation.

Modules:
- windrex.core: Weibull, wind rose, shear, temporal, wake, capacity factor
- windrex.data: Open-Meteo, NASA POWER, ERA5, terrain, LULC, turbine DB
- windrex.economics: Financial analysis and LCOE sensitivity
- windrex.analysis: MCDA engine and grid evaluation
- windrex.regional: Regional analyzer and zone generation
"""

__version__ = "0.3.0"
__author__ = "WindreX Development Team"

from .config import (
    DEFAULT_LULC_SCORES,
    CriterionConfig,
    MCDAConfig,
    TurbineSpec,
    WindConfig,
)
from .core.shear import compute_wind_shear, extrapolate_speed
from .core.temporal import compute_diurnal_pattern, compute_seasonal_pattern
from .core.wake import compute_array_efficiency, compute_spacing_curve, jensen_wake_deficit
from .core.weibull import fit_weibull, weibull_mean_power_density, weibull_pdf
from .core.wind_rose import WindRoseData, compute_wind_rose

__all__ = [
    "__version__",
    # Config
    "CriterionConfig",
    "DEFAULT_LULC_SCORES",
    "MCDAConfig",
    "TurbineSpec",
    "WindConfig",
    # Weibull
    "fit_weibull",
    "weibull_pdf",
    "weibull_mean_power_density",
    # Wind rose
    "compute_wind_rose",
    "WindRoseData",
    # Shear
    "compute_wind_shear",
    "extrapolate_speed",
    # Temporal
    "compute_diurnal_pattern",
    "compute_seasonal_pattern",
    # Wake
    "jensen_wake_deficit",
    "compute_array_efficiency",
    "compute_spacing_curve",
]


def __getattr__(name):
    """Lazy import for heavy modules."""
    if name == "compute_wind_hourly_cf":
        from .core.capacity_factor import compute_wind_hourly_cf
        return compute_wind_hourly_cf
    if name == "WindAnalyzer":
        from .regional.analyzer import WindAnalyzer
        return WindAnalyzer
    if name == "fetch_wind":
        from .data.sources import fetch_wind
        return fetch_wind
    if name in ("compute_wind_financials", "WindFinancialInputs", "WindFinancialResults"):
        from .economics import financial
        return getattr(financial, name)
    if name == "compute_lcoe_sensitivity":
        from .economics.sensitivity import compute_lcoe_sensitivity
        return compute_lcoe_sensitivity
    if name == "load_turbine_database":
        from .data.turbine_db import load_turbine_database
        return load_turbine_database
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

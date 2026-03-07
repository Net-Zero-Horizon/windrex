"""LCOE sensitivity analysis for wind projects."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from windrex.economics.financial import WindFinancialInputs, compute_wind_financials


def compute_lcoe_sensitivity(
    inputs: WindFinancialInputs,
    param_name: str,
    values: list[float],
    max_workers: int = 0,
) -> list[float]:
    """Compute LCOE for a range of values of one parameter.

    Parameters
    ----------
    inputs : WindFinancialInputs
        Base financial parameters.
    param_name : str
        Parameter name to vary (must match a WindFinancialInputs field).
    values : list[float]
        Values to sweep.
    max_workers : int
        Thread pool size (0 = auto).

    Returns
    -------
    list[float]
        LCOE values for each swept parameter value.
    """

    def _eval(val):
        modified = WindFinancialInputs(
            capacity_mw=inputs.capacity_mw,
            capacity_factor=inputs.capacity_factor,
            capex_per_kw=inputs.capex_per_kw,
            opex_per_kw_yr=inputs.opex_per_kw_yr,
            discount_rate=inputs.discount_rate,
            lifetime_years=inputs.lifetime_years,
            electricity_price=inputs.electricity_price,
            degradation_rate=inputs.degradation_rate,
        )
        if hasattr(modified, param_name):
            setattr(modified, param_name, val)
        return compute_wind_financials(modified).lcoe

    workers = max_workers if max_workers > 0 else (os.cpu_count() or 4)
    n_workers = min(workers, len(values))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(_eval, values))

"""Wind project financial analysis.

Computes LCOE, NPV, IRR, and payback period for wind energy projects.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WindFinancialInputs:
    """Input parameters for wind project financial analysis."""

    capacity_mw: float = 10.0
    capacity_factor: float = 0.30
    capex_per_kw: float = 1300.0  # $/kW
    opex_per_kw_yr: float = 25.0  # $/kW/year
    discount_rate: float = 0.08   # 8%
    lifetime_years: int = 25
    electricity_price: float = 50.0  # $/MWh
    degradation_rate: float = 0.005  # 0.5%/year


@dataclass
class WindFinancialResults:
    """Output of wind project financial analysis."""

    lcoe: float = 0.0           # $/MWh
    npv: float = 0.0            # $
    irr: float = 0.0            # fraction
    annual_revenue: float = 0.0 # $/year (year 1)
    annual_opex: float = 0.0    # $/year
    payback_years: float = 0.0
    total_generation_mwh: float = 0.0  # lifetime total
    capex_total: float = 0.0    # $


def _crf(r: float, n: int) -> float:
    """Capital Recovery Factor."""
    if r <= 0:
        return 1.0 / n if n > 0 else 1.0
    factor = (1 + r) ** n
    return r * factor / (factor - 1)


def compute_wind_financials(inputs: WindFinancialInputs) -> WindFinancialResults:
    """Compute LCOE, NPV, IRR for a wind project.

    Parameters
    ----------
    inputs : WindFinancialInputs
        Project financial parameters.

    Returns
    -------
    WindFinancialResults
        Financial analysis results.
    """
    cap_kw = inputs.capacity_mw * 1000.0
    capex_total = cap_kw * inputs.capex_per_kw
    annual_opex = cap_kw * inputs.opex_per_kw_yr

    annual_gen_yr1 = inputs.capacity_mw * inputs.capacity_factor * 8760.0
    annual_revenue_yr1 = annual_gen_yr1 * inputs.electricity_price

    # LCOE
    crf = _crf(inputs.discount_rate, inputs.lifetime_years)
    annual_capex_equiv = capex_total * crf
    lcoe = (annual_capex_equiv + annual_opex) / annual_gen_yr1 if annual_gen_yr1 > 0 else 0.0

    # NPV
    npv = -capex_total
    total_gen = 0.0
    cumulative_cf = 0.0
    payback_years = float(inputs.lifetime_years)
    payback_found = False

    for t in range(1, inputs.lifetime_years + 1):
        degradation_factor = (1 - inputs.degradation_rate) ** (t - 1)
        gen_t = annual_gen_yr1 * degradation_factor
        revenue_t = gen_t * inputs.electricity_price
        cash_flow_t = revenue_t - annual_opex
        npv += cash_flow_t / (1 + inputs.discount_rate) ** t
        total_gen += gen_t
        cumulative_cf += cash_flow_t
        if not payback_found and cumulative_cf >= capex_total:
            prev_cum = cumulative_cf - cash_flow_t
            frac = (capex_total - prev_cum) / cash_flow_t if cash_flow_t > 0 else 1.0
            payback_years = t - 1 + frac
            payback_found = True

    irr = _compute_irr(
        capex_total, annual_gen_yr1, annual_opex,
        inputs.electricity_price, inputs.degradation_rate,
        inputs.lifetime_years,
    )

    return WindFinancialResults(
        lcoe=lcoe,
        npv=npv,
        irr=irr,
        annual_revenue=annual_revenue_yr1,
        annual_opex=annual_opex,
        payback_years=payback_years,
        total_generation_mwh=total_gen,
        capex_total=capex_total,
    )


def _compute_irr(
    capex: float,
    annual_gen_yr1: float,
    annual_opex: float,
    price: float,
    degradation: float,
    lifetime: int,
) -> float:
    """Compute IRR via bisection."""

    def npv_at_rate(r: float) -> float:
        val = -capex
        for t in range(1, lifetime + 1):
            deg = (1 - degradation) ** (t - 1)
            cf = annual_gen_yr1 * deg * price - annual_opex
            val += cf / (1 + r) ** t
        return val

    lo, hi = -0.5, 2.0
    if npv_at_rate(lo) < 0:
        return lo
    if npv_at_rate(hi) > 0:
        return hi

    for _ in range(100):
        mid = (lo + hi) / 2.0
        if npv_at_rate(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    return (lo + hi) / 2.0

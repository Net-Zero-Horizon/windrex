"""Tests for windrex.economics.financial."""

import pytest

from windrex.economics.financial import (
    WindFinancialInputs,
    WindFinancialResults,
    compute_wind_financials,
)


class TestFinancials:
    def test_basic(self):
        inputs = WindFinancialInputs()
        result = compute_wind_financials(inputs)
        assert isinstance(result, WindFinancialResults)
        assert result.lcoe > 0
        assert result.capex_total > 0
        assert result.total_generation_mwh > 0

    def test_lcoe_increases_with_capex(self):
        base = compute_wind_financials(WindFinancialInputs(capex_per_kw=1000))
        high = compute_wind_financials(WindFinancialInputs(capex_per_kw=2000))
        assert high.lcoe > base.lcoe

    def test_lcoe_decreases_with_cf(self):
        low_cf = compute_wind_financials(WindFinancialInputs(capacity_factor=0.20))
        high_cf = compute_wind_financials(WindFinancialInputs(capacity_factor=0.40))
        assert low_cf.lcoe > high_cf.lcoe

    def test_npv_positive_for_cheap_wind(self):
        inputs = WindFinancialInputs(
            capacity_factor=0.45,
            capex_per_kw=800,
            electricity_price=80,
        )
        result = compute_wind_financials(inputs)
        assert result.npv > 0
        assert result.irr > inputs.discount_rate

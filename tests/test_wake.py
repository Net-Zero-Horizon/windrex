"""Tests for windrex.core.wake."""

import numpy as np
import pytest

from windrex.core.wake import jensen_wake_deficit, compute_array_efficiency
from windrex.core.wind_rose import WindRoseData


class TestJensenWakeDeficit:
    def test_positive_downstream(self):
        deficit = jensen_wake_deficit(500, 112, 0.8)
        assert 0 < deficit < 1

    def test_zero_downstream(self):
        assert jensen_wake_deficit(0, 112, 0.8) == 0.0

    def test_increases_with_ct(self):
        d1 = jensen_wake_deficit(500, 112, 0.4)
        d2 = jensen_wake_deficit(500, 112, 0.8)
        assert d2 > d1

    def test_decreases_with_distance(self):
        d1 = jensen_wake_deficit(200, 112, 0.8)
        d2 = jensen_wake_deficit(1000, 112, 0.8)
        assert d1 > d2


class TestArrayEfficiency:
    def _uniform_rose(self, n_sectors=16):
        sectors = np.arange(n_sectors) * (360 / n_sectors)
        freqs = np.ones(n_sectors) / n_sectors
        speeds = np.ones(n_sectors) * 8.0
        return WindRoseData(sectors=sectors, frequencies=freqs, mean_speeds=speeds)

    def test_single_turbine(self):
        eff = compute_array_efficiency(1, 5.0, 112, 0.8, self._uniform_rose())
        assert eff == 1.0

    def test_efficiency_less_than_one(self):
        eff = compute_array_efficiency(25, 5.0, 112, 0.8, self._uniform_rose())
        assert 0.5 < eff < 1.0

    def test_wider_spacing_better(self):
        eff_close = compute_array_efficiency(9, 3.0, 112, 0.8, self._uniform_rose())
        eff_wide = compute_array_efficiency(9, 10.0, 112, 0.8, self._uniform_rose())
        assert eff_wide > eff_close

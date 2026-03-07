"""Tests for windrex.core.capacity_factor (offline parts)."""

import numpy as np
import pytest

from windrex.core.capacity_factor import normalize_to_8760, _wind_speed_to_hourly_cf


class TestNormalizeTo8760:
    def test_exact_8760(self):
        cf = np.ones(8760)
        result = normalize_to_8760(cf)
        assert len(result) == 8760

    def test_leap_year_8784(self):
        cf = np.ones(8784)
        result = normalize_to_8760(cf)
        assert len(result) == 8760

    def test_short_padded(self):
        cf = np.ones(100)
        result = normalize_to_8760(cf)
        assert len(result) == 8760
        assert result[99] == 1.0
        assert result[100] == 0.0  # padded with zeros

    def test_too_long_trimmed(self):
        cf = np.ones(9000)
        result = normalize_to_8760(cf)
        assert len(result) == 8760


class TestWindSpeedToCF:
    def test_basic(self):
        ws = np.array([5.0, 10.0, 15.0, 20.0])
        pc_ws = [0, 5, 10, 15, 20, 25]
        pc_mw = [0, 0.3, 1.5, 3.0, 3.0, 0]
        rated = 3.0

        cf = _wind_speed_to_hourly_cf(ws, pc_ws, pc_mw, rated)
        assert len(cf) == 4
        assert cf[0] == pytest.approx(0.1)  # 0.3/3.0
        assert cf[1] == pytest.approx(0.5)  # 1.5/3.0
        assert np.all(cf >= 0)
        assert np.all(cf <= 1)

    def test_empty_power_curve(self):
        cf = _wind_speed_to_hourly_cf(np.array([5.0]), [], [], 3.0)
        assert cf[0] == 0.0

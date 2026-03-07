"""Tests for windrex.core.wind_rose."""

import numpy as np
import pytest

from windrex.core.wind_rose import compute_wind_rose, WindRoseData


class TestWindRose:
    def test_uniform_directions(self):
        n = 10000
        rng = np.random.default_rng(42)
        speeds = rng.uniform(3, 12, n)
        dirs = rng.uniform(0, 360, n)
        rose = compute_wind_rose(speeds, dirs, n_sectors=16)

        assert isinstance(rose, WindRoseData)
        assert len(rose.sectors) == 16
        assert len(rose.frequencies) == 16
        assert len(rose.mean_speeds) == 16
        assert rose.frequencies.sum() == pytest.approx(1.0)

    def test_single_direction(self):
        speeds = np.array([5.0] * 100)
        dirs = np.array([90.0] * 100)
        rose = compute_wind_rose(speeds, dirs, n_sectors=8)

        # All in one sector
        assert rose.frequencies.max() == pytest.approx(1.0)
        assert np.count_nonzero(rose.frequencies) == 1

    def test_wrapping_around_zero(self):
        # Test directions near 0/360
        speeds = np.array([5.0] * 100)
        dirs = np.array([355.0] * 50 + [5.0] * 50)
        rose = compute_wind_rose(speeds, dirs, n_sectors=16)

        # Both should end up in the sector centered at 0
        assert rose.frequencies[0] > 0.9

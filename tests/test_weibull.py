"""Tests for windrex.core.weibull."""

import numpy as np
import pytest

from windrex.core.weibull import fit_weibull, weibull_pdf, weibull_mean_power_density


class TestFitWeibull:
    def test_basic_fit(self):
        rng = np.random.default_rng(42)
        speeds = rng.weibull(2.0, 5000) * 7.0
        k, A = fit_weibull(speeds)
        assert 1.5 < k < 2.5
        assert 5.0 < A < 9.0

    def test_few_samples(self):
        k, A = fit_weibull(np.array([5.0, 6.0, 7.0]))
        assert k == 2.0
        assert A == pytest.approx(6.0)

    def test_empty(self):
        k, A = fit_weibull(np.array([]))
        assert k == 2.0
        assert A == 6.0

    def test_negative_filtered(self):
        speeds = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        k, A = fit_weibull(speeds)
        assert k > 0
        assert A > 0


class TestWeibullPDF:
    def test_shape(self):
        x = np.linspace(0, 20, 100)
        pdf = weibull_pdf(x, k=2.0, A=7.0)
        assert pdf.shape == (100,)
        assert np.all(pdf >= 0)

    def test_zero_at_zero(self):
        pdf = weibull_pdf(np.array([0.0]), k=2.0, A=7.0)
        assert pdf[0] == 0.0

    def test_integrates_to_one(self):
        x = np.linspace(0.01, 30, 10000)
        pdf = weibull_pdf(x, k=2.0, A=7.0)
        integral = np.trapezoid(pdf, x)
        assert integral == pytest.approx(1.0, abs=0.01)


class TestMeanPowerDensity:
    def test_positive(self):
        mpd = weibull_mean_power_density(k=2.0, A=7.0)
        assert mpd > 0

    def test_scales_with_speed(self):
        mpd1 = weibull_mean_power_density(k=2.0, A=5.0)
        mpd2 = weibull_mean_power_density(k=2.0, A=10.0)
        assert mpd2 > mpd1 * 7  # ~8x because A^3

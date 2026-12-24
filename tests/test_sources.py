"""Each weather source asks for its own data, and all of them use the turbine's
hub height and power curve."""

import numpy as np
import pytest

from windrex import compute_wind_hourly_cf
from windrex.data import era5
from windrex.data.sources import SOURCES, check_source, fetch_wind, source_time_zone


class _Answer:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_names():
    assert [check_source(s) for s in SOURCES] == list(SOURCES)
    for bad in ("era5_cds", "openmeteo", ""):
        with pytest.raises(ValueError, match="source"):
            fetch_wind(0.0, 0.0, 2023, 80, bad)
        with pytest.raises(ValueError, match="source"):
            compute_wind_hourly_cf(0.0, 0.0, 2023, bad)


@pytest.mark.parametrize("lon,zone", [(0.0, "UTC"), (-82.4, "Etc/GMT+5"), (139.7, "Etc/GMT-9")])
def test_nasa_power_is_in_solar_time_and_the_others_in_utc(lon, zone):
    assert source_time_zone("nasa_power", lon) == zone
    assert {source_time_zone(s, lon) for s in SOURCES if s != "nasa_power"} == {"UTC"}


@pytest.mark.parametrize("source,model", [("open_meteo", None), ("era5", "era5")])
def test_open_meteo_serves_its_best_match_and_era5(monkeypatch, source, model):
    import requests

    asked = {}

    def get(url, params, timeout):
        asked.update(params)
        return _Answer({"hourly": {"wind_speed_10m": [4.0, 0.0], "wind_speed_100m": [8.0, 6.0],
                                   "wind_direction_100m": [90.0, 270.0],
                                   "time": ["2022-01-01T00:00", "2022-01-01T01:00"]}})

    monkeypatch.setattr(requests, "get", get)
    speed, direction, stamps = fetch_wind(23.1, -82.4, 2022, 80, source, return_direction=True)
    assert asked.get("models") == model and asked["timezone"] == "UTC"
    # Hour by hour, the exponent held between 0.05 and 0.50
    np.testing.assert_allclose(speed, [8.0 * 0.8 ** np.log10(2.0), 6.0 * 0.8 ** 0.50])
    assert direction.tolist() == [90.0, 270.0] and stamps[1] == "2022-01-01T01:00"
    np.testing.assert_allclose(fetch_wind(23.1, -82.4, 2022, 100, source), [8.0, 6.0])


def test_copernicus_gives_the_nearest_cell_at_hub_height(copernicus):
    # No grid point lies within 0.05 degrees of Havana
    speed, direction, stamps = fetch_wind(23.13, -82.38, 2022, 150, "era5_atlite",
                                          return_direction=True)
    at_100 = np.arange(8760) % 24 + (23.25 - 18.0) + (-82.5 + 80.0) / 10
    np.testing.assert_allclose(speed, at_100 * 1.5 ** 0.2)
    np.testing.assert_allclose(direction, 270.0)      # it comes from the west
    assert (stamps[0], stamps[-1]) == ("2022-01-01T00:00", "2022-12-31T23:00")


def test_one_request_for_all_the_places_and_the_file_is_kept(copernicus):
    places = [(20.0, -76.0), (23.13, -82.38), (21.4, -79.0)]
    path = era5.download_era5(places, 2022)
    for lat, lon in places:
        assert era5.download_era5([(lat, lon)], 2022) == path
        fetch_wind(lat, lon, 2022, 80, "era5_atlite")
    assert len(copernicus) == 1
    era5.download_era5([(18.0, -76.8)], 2022)      # out of the kept box
    era5.download_era5([places[0]], 2021)          # another year
    assert len(copernicus) == 3


@pytest.mark.parametrize("source", SOURCES)
def test_every_source_uses_the_turbine_given(monkeypatch, source):
    import windrex.data.sources as sources

    asked = []

    def fetch(lat, lon, year, hub, src, return_direction=False):
        asked.append((hub, src))
        return np.full(8784, 5.0)

    monkeypatch.setattr(sources, "fetch_wind", fetch)
    cf = compute_wind_hourly_cf(18.0, -77.0, 2024, source, hub_height=120, rated_power_mw=2.0,
                                wind_speeds=np.array([0.0, 10.0, 25.0]),
                                power_curve=np.array([0.0, 2.0, 2.0]))
    assert asked == [(120, source)]
    assert cf.shape == (8760,) and cf == pytest.approx(0.5)


def test_a_failed_download_is_all_zeros(monkeypatch):
    import windrex.data.sources as sources

    monkeypatch.setattr(sources, "fetch_wind", lambda *a, **k: None)
    cf = compute_wind_hourly_cf(18.0, -77.0, 2023)
    assert cf.shape == (8760,) and not cf.any()

"""The regional analysis: the turbine and the criteria of the configuration in
each cell of the domain, and a table that the development zones are made of."""

import numpy as np
import pytest

from windrex.config import CriterionConfig, MCDAConfig, TurbineSpec, WindConfig
from windrex.regional.analyzer import WindAnalyzer

shapely = pytest.importorskip("shapely")
pytest.importorskip("geopandas")

BOUNDS = (18.0, -78.0, 19.0, -76.0)
TURBINE = TurbineSpec(key="t", rated_power_mw=5.0, wind_speeds=[0.0, 20.0, 25.0],
                      power_curve=[0.0, 5.0, 5.0])


def _config(**k):
    return WindConfig(**{**{"bounds": BOUNDS, "turbine": TURBINE, "grid_resolution": 0.5,
                                "year": 2023, "hub_height_m": 110.0}, **k})


@pytest.fixture
def world(monkeypatch):
    """Faster wind to the north; the south-west corner has no data."""
    import windrex.data.lulc
    import windrex.data.sources
    import windrex.data.terrain

    seen = {}

    def fetch(lat, lon, year, hub, source, return_direction):
        seen["hub"] = hub
        if (lat, lon) == (18.25, -77.75):
            return None
        return np.full(8760, 10.0 * (lat - 17.0)), np.full(8760, 90.0), ["t"] * 8760

    def lulc(pts, bounds, scores, installation, max_workers):
        seen.update(scores=scores, installation=installation)
        return [0.9] * len(pts)

    monkeypatch.setattr(windrex.data.sources, "fetch_wind", fetch)
    monkeypatch.setattr(windrex.data.lulc, "fetch_lulc", lulc)
    monkeypatch.setattr(windrex.data.terrain, "fetch_terrain", lambda pts, *a: (
        [10.0] * len(pts), [2.0 + p["lat"] for p in pts]))
    return seen


def test_the_summary_has_a_row_per_cell(world):
    summary = WindAnalyzer(_config(installation="offshore", min_capacity_factor=0.7)).run()
    table = summary.results_gdf
    assert summary.total_cells == len(table) == 7 == len(summary.hourly_data)
    np.testing.assert_allclose(table.capacity_factor, (table.lat - 17.0) / 2)
    assert (summary.cf_min, summary.cf_max) == (pytest.approx(0.625), pytest.approx(0.875))
    # Four cells above the minimum, a 5 MW turbine in each
    assert (summary.feasible_cells, summary.total_capacity_mw) == (4, 20.0)
    assert {"elevation", "slope", "lulc_score", "dist_grid_km", "mcda_score"} <= set(table.columns)
    assert (table.geometry.x == table.lon).all() and (table.geometry.y == table.lat).all()
    assert world["hub"] == 110.0 and world["installation"] == "offshore"
    cell = summary.hourly_data[(18.75, -77.75)]
    assert cell.wind_speed[0] == 17.5 and cell.wind_direction[0] == 90.0
    assert summary.to_dict()["total_cells"] == 7


def test_the_configured_criteria_and_method_count(world):
    """The weather source's name used to be taken for the weighting method, and
    the criteria for the defaults."""
    def best(method="manual", **criteria):
        mcda = MCDAConfig(method=method, criteria=criteria, lulc_scores={10: 1.0})
        summary = WindAnalyzer(_config(mcda=mcda)).run()
        table = summary.results_gdf
        return table.loc[table.mcda_score.idxmax(), "lat"], summary.computed_weights

    cf, flat = CriterionConfig(True, 3.0), CriterionConfig(True, 1.0, "minimize")
    assert best(capacity_factor=cf, slope=flat) == (
        18.75, {"capacity_factor": 0.75, "slope": 0.25})
    assert best(capacity_factor=CriterionConfig(False), slope=flat) == (18.25, {"slope": 1.0})
    assert world["scores"] == {10: 1.0}
    _, entropy = best("entropy", capacity_factor=cf, slope=flat)
    assert sum(entropy.values()) == pytest.approx(1.0) and entropy["capacity_factor"] != 0.75


def test_only_the_cells_of_the_polygon(world):
    triangle = shapely.Polygon([(-76.0, 18.0), (-76.0, 19.0), (-78.0, 19.0)])
    summary = WindAnalyzer(_config(), polygon=triangle).run()
    assert 0 < summary.total_cells < 7
    assert summary.results_gdf.within(triangle).all()
    assert WindAnalyzer(_config(), polygon=shapely.Polygon()).run().total_cells == 0


def test_the_zones_come_out_of_the_table(world):
    pytest.importorskip("sklearn")
    from windrex.regional.zones import generate_development_zones

    table = WindAnalyzer(_config()).run().results_gdf
    zones = generate_development_zones(table, 0.0, 0.0, 5.0, grid_resolution_deg=0.5,
                                       turbine_capacity_mw=5.0)
    assert zones.num_sites.sum() == len(table)
    assert zones.total_capacity_mw.sum() == 5.0 * len(table)


def test_copernicus_is_asked_once_for_the_domain(world, monkeypatch):
    import windrex.data.era5 as era5

    asked = []
    monkeypatch.setattr(era5, "download_era5", lambda cells, year: asked.append(list(cells)))
    WindAnalyzer(_config(data_source="era5_atlite")).run()
    assert [len(cells) for cells in asked] == [8]


def test_an_unknown_source_is_an_error(world):
    with pytest.raises(ValueError, match="source"):
        WindAnalyzer(_config(data_source="merra")).run()

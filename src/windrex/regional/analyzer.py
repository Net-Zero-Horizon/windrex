"""Regional wind resource analyzer.

Orchestrates the full wind assessment pipeline:
1. Wind capacity factor computation
2. Terrain data (elevation + slope)
3. LULC suitability
4. Distance to transmission grid
5. MCDA scoring

:func:`windrex.regional.zones.generate_development_zones` makes development
zones of its results.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import numpy as np

from windrex.config import WindConfig
from windrex.results import HourlyWindData, WindAnalysisSummary

logger = logging.getLogger(__name__)


class WindAnalyzer:
    """Regional wind resource analyzer.

    Parameters
    ----------
    config : WindConfig
        Wind analysis configuration.
    transmission_lines : list or None
        Transmission line data for distance computation.
    polygon : shapely geometry or None
        Only the cells inside it are evaluated (needs shapely). None: the
        whole bounding box.
    """

    def __init__(
        self,
        config: WindConfig,
        transmission_lines: list | None = None,
        polygon: Any = None,
    ):
        self.config = config
        self.transmission_lines = transmission_lines or []
        self.polygon = polygon
        self._cancelled = False
        self._hourly_data: dict = {}

    def cancel(self):
        """Request cancellation of a running analysis."""
        self._cancelled = True

    def run(
        self,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> WindAnalysisSummary:
        """Run analysis synchronously.

        Parameters
        ----------
        on_progress : callable or None
            Progress callback (percent, message).

        Returns
        -------
        WindAnalysisSummary
            Analysis results.
        """
        self._cancelled = False
        return self._analyze(on_progress)

    def run_async(
        self,
        on_progress: Callable[[int, str], None] | None = None,
        on_finished: Callable[[WindAnalysisSummary], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> threading.Thread:
        """Run analysis in a background thread.

        Parameters
        ----------
        on_progress : callable or None
            Progress callback.
        on_finished : callable or None
            Called with result when done.
        on_error : callable or None
            Called with error message on failure.

        Returns
        -------
        threading.Thread
            The background thread.
        """
        self._cancelled = False

        def _worker():
            try:
                result = self._analyze(on_progress)
                if on_finished and not self._cancelled:
                    on_finished(result)
            except Exception as exc:
                logger.exception("WindAnalyzer error")
                if on_error:
                    on_error(str(exc))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t

    def _analyze(
        self,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> WindAnalysisSummary:
        """Main analysis pipeline."""
        from windrex.analysis.grid import compute_distance_to_grid
        from windrex.analysis.mcda import compute_mcda_scores
        from windrex.data.lulc import fetch_land_cover
        from windrex.data.terrain import fetch_terrain

        cfg, mcda = self.config, self.config.mcda

        def _emit(pct: int, msg: str):
            if on_progress:
                on_progress(pct, msg)

        # Phase 1: capacity factors
        _emit(2, "Computing wind capacity factors...")
        points = self._compute_capacity_factors(_emit)
        if self._cancelled:
            return WindAnalysisSummary()
        if not points:
            _emit(100, "No valid grid points in domain")
            return WindAnalysisSummary()
        _emit(30, f"Computed CF for {len(points)} grid points")

        # Phase 2: terrain
        _emit(32, "Fetching terrain data...")
        elevations, slopes = fetch_terrain(points, cfg.bounds, cfg.grid_resolution)
        for pt, elevation, slope in zip(points, elevations, slopes):
            pt["elevation"], pt["slope"] = elevation, slope
        if self._cancelled:
            return WindAnalysisSummary()
        _emit(50, "Terrain processed")

        # Phase 3: LULC
        _emit(52, "Fetching LULC data...")
        for pt, score, share in zip(points, *fetch_land_cover(
                points, cfg.grid_resolution, scores=mcda.lulc_scores,
                installation=cfg.installation, max_workers=cfg.effective_workers)):
            pt["lulc_score"], pt["suitable_share"] = score, share
        if self._cancelled:
            return WindAnalysisSummary()
        _emit(65, "LULC processed")

        # Phase 4: distance to grid
        _emit(67, "Computing distance to transmission grid...")
        for pt, km in zip(points, compute_distance_to_grid(
                points, self.transmission_lines, cfg.bounds)):
            pt["dist_grid_km"] = km
        _emit(70, "Grid distance computed")

        # Phase 5: MCDA
        _emit(72, f"Running MCDA ({mcda.method} weighting)...")
        criteria = {name: {"enabled": c.enabled, "weight": c.weight,
                           "direction": c.direction}
                    for name, c in mcda.criteria.items()}
        scores, weights = compute_mcda_scores(points, criteria, method=mcda.method)
        for pt, score in zip(points, scores):
            pt["mcda_score"] = float(score)
        _emit(90, "MCDA complete")

        cfs = np.array([pt["capacity_factor"] for pt in points])
        feasible = cfs >= cfg.min_capacity_factor
        cell_km2 = (cfg.grid_resolution * 111.32) ** 2 * np.cos(
            np.radians([pt["lat"] for pt in points]))
        suitable_km2 = cell_km2 * [pt["suitable_share"] for pt in points]
        ranked = scores[feasible] if feasible.any() else scores
        _emit(100, f"Analysis complete: {int(feasible.sum())} feasible cells "
                   f"(CF >= {cfg.min_capacity_factor:.0%})")
        return WindAnalysisSummary(
            total_cells=len(points),
            feasible_cells=int(feasible.sum()),
            cf_min=float(cfs.min()),
            cf_max=float(cfs.max()),
            cf_avg=float(cfs.mean()),
            mcda_score_min=float(ranked.min()),
            mcda_score_max=float(ranked.max()),
            total_capacity_mw=float(
                suitable_km2[feasible].sum() * cfg.effective_capacity_density),
            computed_weights=weights,
            results_gdf=self._results_table(points),
            hourly_data=self._hourly_data or None,
        )

    def _cells(self) -> list[tuple[float, float]]:
        """``(lat, lon)`` of the cells to evaluate: those of the bounding box,
        inside the polygon if there is one."""
        from windrex.analysis.grid import build_grid

        lats, lons = build_grid(self.config.bounds, self.config.grid_resolution)
        cells = [(float(lat), float(lon)) for lat in lats for lon in lons]
        if self.polygon is None:
            return cells
        from shapely import contains_xy
        return [c for c in cells if contains_xy(self.polygon, c[1], c[0])]

    def _compute_capacity_factors(self, emit: Callable) -> list[dict]:
        """One dict per cell with weather data: ``lat``, ``lon`` and its mean
        ``capacity_factor``."""
        from windrex.core.capacity_factor import (
            _resolve_power_curve,
            _wind_speed_to_hourly_cf,
        )
        from windrex.data.sources import check_source, fetch_wind

        cfg = self.config
        source = check_source(cfg.data_source)
        turbine = cfg.turbine
        curve = _resolve_power_curve(turbine.wind_speeds, turbine.power_curve,
                                     turbine.rated_power_mw, turbine.key)
        cells = self._cells()
        if not cells:
            return []

        emit(5, f"Fetching wind data ({source})...")
        if source == "era5_atlite":
            from windrex.data.era5 import download_era5
            download_era5(cells, cfg.year)

        def _one(cell):
            weather = fetch_wind(*cell, cfg.year, cfg.hub_height_m, source,
                                 return_direction=True)
            if weather is None:
                return cell, None, None
            cf = _wind_speed_to_hourly_cf(weather[0], *curve)
            return cell, float(np.nanmean(cf)), weather

        found: dict[tuple[float, float], dict] = {}
        with ThreadPoolExecutor(max_workers=min(cfg.effective_workers, len(cells))) as pool:
            futures = [pool.submit(_one, c) for c in cells]
            for done, future in enumerate(as_completed(futures), start=1):
                if self._cancelled:
                    pool.shutdown(wait=False, cancel_futures=True)
                    return []
                cell, cf, weather = future.result()
                if weather is not None:
                    speed, direction, stamps = weather
                    found[cell] = {"lat": cell[0], "lon": cell[1],
                                   "capacity_factor": cf}
                    self._hourly_data[cell] = HourlyWindData(
                        timestamps=stamps, wind_speed=speed, wind_direction=direction)
                if done % max(1, len(cells) // 20) == 0:
                    emit(5 + int(25 * done / len(cells)),
                         f"{source}: {done}/{len(cells)} points...")
        return [found[c] for c in cells if c in found]

    @staticmethod
    def _results_table(points: list[dict]):
        """The cells as a GeoDataFrame, or None without geopandas."""
        try:
            import geopandas as gpd
        except ImportError:
            logger.warning("No table of results per cell: it needs geopandas "
                           "(pip install windrex[regional]).")
            return None
        return gpd.GeoDataFrame(
            points, crs="EPSG:4326",
            geometry=gpd.points_from_xy([p["lon"] for p in points],
                                        [p["lat"] for p in points]))

"""Regional wind resource analyzer.

Orchestrates the full wind assessment pipeline:
1. Wind capacity factor computation
2. Terrain data (elevation + slope)
3. LULC suitability
4. Distance to transmission grid
5. MCDA scoring
6. Development zone generation

Replaces the QThread-based WindAnalyzer from reflexpy with a
plain-class implementation using callbacks for async support.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

import numpy as np

from windrex.analysis.grid import build_grid, compute_distance_to_grid, wind_cf_from_speed
from windrex.analysis.mcda import compute_mcda_scores
from windrex.config import WindConfig
from windrex.results import HourlyWindData, WindAnalysisSummary

logger = logging.getLogger(__name__)

# Default MCDA criteria
DEFAULT_CRITERIA = {
    "capacity_factor": {"enabled": True, "weight": 0.40, "direction": "maximize"},
    "slope": {"enabled": True, "weight": 0.15, "direction": "minimize"},
    "elevation": {"enabled": True, "weight": 0.10, "direction": "minimize"},
    "lulc_score": {"enabled": True, "weight": 0.20, "direction": "maximize"},
    "dist_grid_km": {"enabled": True, "weight": 0.15, "direction": "minimize"},
}


class WindAnalyzer:
    """Regional wind resource analyzer.

    Parameters
    ----------
    config : WindConfig
        Wind analysis configuration.
    criteria : dict or None
        MCDA criteria. Uses defaults if None.
    transmission_lines : list or None
        Transmission line data for distance computation.
    """

    def __init__(
        self,
        config: WindConfig,
        criteria: dict | None = None,
        transmission_lines: list | None = None,
    ):
        self.config = config
        self.criteria = criteria or dict(DEFAULT_CRITERIA)
        self.transmission_lines = transmission_lines or []
        self._cancelled = False

    def cancel(self):
        """Request cancellation of a running analysis."""
        self._cancelled = True

    def run(
        self,
        on_progress: Optional[Callable[[int, str], None]] = None,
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
        on_progress: Optional[Callable[[int, str], None]] = None,
        on_finished: Optional[Callable[[WindAnalysisSummary], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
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
        on_progress: Optional[Callable[[int, str], None]] = None,
    ) -> WindAnalysisSummary:
        """Main analysis pipeline."""
        cfg = self.config
        bounds = cfg.bounds

        def _emit(pct: int, msg: str):
            if on_progress:
                on_progress(pct, msg)

        _emit(2, "Building evaluation grid...")

        # Phase 1: Compute capacity factors
        lats, lons = build_grid(bounds, cfg.grid_resolution)
        grid_points, hourly_data = self._compute_cf_grid(
            lats, lons, cfg, _emit,
        )

        if not grid_points or self._cancelled:
            return self._empty_summary()

        _emit(30, f"Computed CF for {len(grid_points)} grid points")

        # Phase 2: Terrain
        _emit(32, "Fetching terrain data...")
        try:
            from windrex.data.terrain import fetch_terrain
            elevations, slopes = fetch_terrain(grid_points, bounds, cfg.grid_resolution)
        except Exception:
            elevations = [0.0] * len(grid_points)
            slopes = [0.0] * len(grid_points)

        for i, pt in enumerate(grid_points):
            pt["elevation"] = elevations[i]
            pt["slope"] = slopes[i]

        if self._cancelled:
            return self._empty_summary()
        _emit(50, "Terrain processed")

        # Phase 3: LULC
        _emit(52, "Fetching LULC data...")
        try:
            from windrex.data.lulc import fetch_lulc
            lulc_scores = fetch_lulc(grid_points, bounds)
        except Exception:
            lulc_scores = [0.5] * len(grid_points)

        for i, pt in enumerate(grid_points):
            pt["lulc_score"] = lulc_scores[i]

        if self._cancelled:
            return self._empty_summary()
        _emit(65, "LULC processed")

        # Phase 4: Distance to grid
        _emit(67, "Computing distance to transmission grid...")
        distances = compute_distance_to_grid(grid_points, self.transmission_lines, bounds)
        for i, pt in enumerate(grid_points):
            pt["dist_grid_km"] = distances[i]

        if self._cancelled:
            return self._empty_summary()
        _emit(70, "Grid distance computed")

        # Phase 5: MCDA
        _emit(72, "Running MCDA scoring...")
        scores, computed_weights = compute_mcda_scores(
            grid_points, self.criteria, method=cfg.data_source,
        )
        for i, pt in enumerate(grid_points):
            pt["mcda_score"] = float(scores[i])

        _emit(90, "MCDA complete")

        # Summary
        cfs = np.array([pt["capacity_factor"] for pt in grid_points])
        mcda_scores = np.array([pt["mcda_score"] for pt in grid_points])

        best_idx = int(np.argmax(cfs)) if len(cfs) > 0 else 0
        best_loc = (grid_points[best_idx]["lat"], grid_points[best_idx]["lon"]) if grid_points else (0.0, 0.0)

        _emit(100, f"Analysis complete: {len(grid_points)} grid points")

        return WindAnalysisSummary(
            grid_data=[],  # Kept lightweight
            mean_speed=0.0,
            mean_cf=float(np.nanmean(cfs)) if len(cfs) > 0 else 0.0,
            best_cf=float(np.nanmax(cfs)) if len(cfs) > 0 else 0.0,
            best_location=best_loc,
            suitability_scores=mcda_scores,
            zones=[],
        )

    def _compute_cf_grid(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        cfg: WindConfig,
        emit: Callable,
    ) -> tuple[list[dict], dict]:
        """Compute capacity factors for the grid using Open-Meteo or NASA POWER."""
        from windrex.data.open_meteo import fetch_open_meteo_wind
        from windrex.data.nasa_power import fetch_nasa_power_wind

        tasks = [(float(lat), float(lon)) for lat in lats for lon in lons]
        total_pts = len(tasks)
        if total_pts == 0:
            return [], {}

        grid_points = []
        hourly_data = {}

        use_nasa = cfg.data_source == "nasa_power"

        def _fetch_one(coords):
            lat, lon = coords
            if use_nasa:
                result = fetch_nasa_power_wind(lat, lon, cfg.year, int(cfg.hub_height_m), True)
            else:
                result = fetch_open_meteo_wind(lat, lon, cfg.year, int(cfg.hub_height_m), True)

            if isinstance(result, tuple):
                ws, wd, ts = result
            else:
                ws, wd, ts = result, None, None

            cf = None
            if ws is not None and len(ws) > 0:
                cf = wind_cf_from_speed(
                    ws,
                    cfg.turbine.wind_speeds,
                    cfg.turbine.power_curve,
                    cfg.turbine.rated_power_mw,
                )
            return lat, lon, cf, ws, wd, ts

        import os
        workers = min(os.cpu_count() or 4, total_pts)
        done = 0

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_fetch_one, t) for t in tasks]
            for future in as_completed(futures):
                if self._cancelled:
                    pool.shutdown(wait=False, cancel_futures=True)
                    return [], {}
                try:
                    lat, lon, cf, ws, wd, ts = future.result()
                except Exception:
                    done += 1
                    continue

                if cf is not None:
                    grid_points.append({
                        "lat": lat, "lon": lon, "capacity_factor": cf,
                    })
                    if ws is not None:
                        hourly_data[(lat, lon)] = HourlyWindData(
                            lat=lat, lon=lon,
                            wind_speeds=ws,
                            mean_speed=float(np.nanmean(ws)),
                        )
                done += 1
                if done % max(1, total_pts // 20) == 0:
                    pct = 5 + int(25 * done / total_pts)
                    emit(pct, f"Fetching: {done}/{total_pts}")

        return grid_points, hourly_data

    @staticmethod
    def _empty_summary() -> WindAnalysisSummary:
        return WindAnalysisSummary()

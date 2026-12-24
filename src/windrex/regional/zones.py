"""Development zone generation for wind resource assessment.

Clusters feasible wind sites using DBSCAN and generates
buffered polygons for development zone delineation.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def generate_development_zones(
    results_gdf,
    min_cf: float,
    min_mcda_score: float,
    buffer_km: float,
    grid_resolution_deg: float = 0.25,
    installation_type: str = "onshore",
    capacity_density: float | None = None,
):
    """Cluster feasible wind sites into development zone polygons.

    Uses DBSCAN clustering with concave/convex hulls and buffering.

    Parameters
    ----------
    results_gdf : GeoDataFrame
        Per-cell results with 'capacity_factor' and 'mcda_score' columns, and
        'suitable_share': the share (0-1) of the cell where a wind farm can be
        built. Without that column, all of it.
    min_cf : float
        Minimum capacity factor to include.
    min_mcda_score : float
        Minimum MCDA composite score.
    buffer_km : float
        Buffer distance around cluster polygons.
    grid_resolution_deg : float
        Grid resolution in degrees for DBSCAN eps.
    installation_type : str
        'onshore' or 'offshore'.
    capacity_density : float or None
        MW per km² of suitable land (offshore: of water). None: the value of
        the installation in :data:`windrex.config.CAPACITY_DENSITY`.

    Returns
    -------
    GeoDataFrame
        Zone polygons with zone_id, area_km2, suitable_km2, num_sites, avg_cf,
        avg_mcda and total_capacity_mw = suitable_km2 x capacity_density.
    """
    import geopandas as gpd
    import numpy as np
    from shapely import MultiPoint, box
    from sklearn.cluster import DBSCAN

    from windrex.config import CAPACITY_DENSITY

    if capacity_density is None:
        capacity_density = CAPACITY_DENSITY[installation_type]

    _EMPTY_COLS = [
        "zone_id", "geometry", "area_km2", "suitable_km2", "num_sites",
        "avg_cf", "avg_mcda", "total_capacity_mw",
    ]

    share = np.ones(len(results_gdf))
    if "suitable_share" in results_gdf.columns:
        share = results_gdf["suitable_share"].to_numpy()
    feasible = results_gdf[
        (results_gdf["capacity_factor"] >= min_cf)
        & (results_gdf["mcda_score"] >= min_mcda_score)
        & (share > 0)
    ].copy()

    if feasible.empty:
        return gpd.GeoDataFrame(
            columns=_EMPTY_COLS, geometry="geometry", crs="EPSG:4326",
        )

    utm_crs = feasible.estimate_utm_crs()
    feasible_utm = feasible.to_crs(utm_crs)

    coords_m = np.column_stack([
        feasible_utm.geometry.x,
        feasible_utm.geometry.y,
    ])

    eps_m = grid_resolution_deg * 111_320.0 * 1.5
    clustering = DBSCAN(eps=eps_m, min_samples=1).fit(coords_m)
    feasible_utm = feasible_utm.copy()
    feasible_utm["cluster"] = clustering.labels_

    # Suitable cells: a zone has no other land, and its capacity counts their
    # suitable share
    half = grid_resolution_deg / 2.0
    x, y = results_gdf.geometry.x.to_numpy(), results_gdf.geometry.y.to_numpy()
    cells = gpd.GeoDataFrame(
        {"share": share}, geometry=box(x - half, y - half, x + half, y + half), crs="EPSG:4326")
    cells = cells[cells["share"] > 0].to_crs(utm_crs)
    clip_mask = cells.union_all()

    buffer_m = buffer_km * 1000.0
    zones: list[dict] = []

    for cluster_id in sorted(feasible_utm["cluster"].unique()):
        if cluster_id == -1:
            continue

        members = feasible_utm[feasible_utm["cluster"] == cluster_id]
        n = len(members)
        points = MultiPoint(list(members.geometry))

        if n == 1:
            zone_geom = points.buffer(buffer_m)
        elif n == 2:
            zone_geom = points.convex_hull.buffer(buffer_m)
        else:
            try:
                from shapely import concave_hull
                hull = concave_hull(points, ratio=0.3)
            except (ImportError, Exception):
                hull = points.convex_hull
            if hull.is_empty or hull.geom_type in ("Point", "LineString"):
                hull = points.convex_hull
            zone_geom = hull.buffer(buffer_m)

        if zone_geom.is_empty:
            continue

        zone_geom = zone_geom.intersection(clip_mask)
        if zone_geom.is_empty:
            continue
        suitable_km2 = float((cells.intersection(zone_geom).area * cells["share"]).sum() / 1e6)

        zones.append({
            "zone_id": f"wind_zone_{cluster_id}",
            "geometry": zone_geom,
            "area_km2": zone_geom.area / 1e6,
            "suitable_km2": suitable_km2,
            "num_sites": n,
            "avg_cf": float(members["capacity_factor"].mean()),
            "avg_mcda": float(members["mcda_score"].mean()),
            "total_capacity_mw": suitable_km2 * capacity_density,
        })

    if not zones:
        return gpd.GeoDataFrame(
            columns=_EMPTY_COLS, geometry="geometry", crs="EPSG:4326",
        )

    return gpd.GeoDataFrame(zones, crs=utm_crs).to_crs("EPSG:4326")

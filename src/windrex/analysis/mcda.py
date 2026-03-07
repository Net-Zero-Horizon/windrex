"""Multi-Criteria Decision Analysis (MCDA) engine.

Supports three weighting methods:
- Shannon entropy weights
- PCA-based weights (first principal component loadings)
- Manual weights (user-supplied)
"""

from __future__ import annotations

import numpy as np


def compute_mcda_scores(
    grid_points: list[dict],
    criteria: dict[str, dict],
    method: str = "entropy",
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute MCDA composite scores for grid points.

    Parameters
    ----------
    grid_points : list[dict]
        List of dicts with criterion values as keys.
    criteria : dict[str, dict]
        Criteria configuration. Each key maps to a dict with:
        - 'enabled': bool
        - 'weight': float (for manual method)
        - 'direction': 'maximize' or 'minimize'
    method : str
        Weighting method: 'entropy', 'pca', or 'manual'.

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        (scores, computed_weights) — composite scores per grid point
        and the weights used.
    """
    enabled = {name: c for name, c in criteria.items() if c.get("enabled", True)}
    criteria_names = list(enabled.keys())
    n_cells = len(grid_points)
    n_criteria = len(criteria_names)

    if n_cells == 0 or n_criteria == 0:
        return np.zeros(n_cells), {}

    # Build raw matrix
    raw_matrix = np.zeros((n_cells, n_criteria))
    for j, name in enumerate(criteria_names):
        for i, pt in enumerate(grid_points):
            raw_matrix[i, j] = pt.get(name, 0.0)

    # Min-max normalization
    norm_matrix = np.zeros_like(raw_matrix)
    for j in range(n_criteria):
        col = raw_matrix[:, j]
        col_min, col_max = col.min(), col.max()
        if col_max - col_min > 1e-10:
            norm_matrix[:, j] = (col - col_min) / (col_max - col_min)
        else:
            norm_matrix[:, j] = 0.5

        # Invert for minimize criteria
        if enabled[criteria_names[j]].get("direction", "maximize") == "minimize":
            norm_matrix[:, j] = 1.0 - norm_matrix[:, j]

    # Compute weights
    if method == "entropy":
        weights = entropy_weights(norm_matrix)
    elif method == "pca":
        weights = pca_weights(norm_matrix)
    else:
        raw_w = np.array([enabled[name].get("weight", 1.0) for name in criteria_names])
        total_w = raw_w.sum()
        weights = raw_w / total_w if total_w > 0 else np.ones(n_criteria) / n_criteria

    computed = {name: float(weights[j]) for j, name in enumerate(criteria_names)}
    scores = norm_matrix @ weights

    return scores, computed


def entropy_weights(norm_matrix: np.ndarray) -> np.ndarray:
    """Compute weights using Shannon entropy method.

    Parameters
    ----------
    norm_matrix : np.ndarray
        Normalized decision matrix, shape (n_alternatives, n_criteria).

    Returns
    -------
    np.ndarray
        Weights per criterion.
    """
    n, m = norm_matrix.shape
    if n <= 1:
        return np.ones(m) / m

    shifted = norm_matrix + 1e-10
    col_sums = shifted.sum(axis=0)
    col_sums[col_sums == 0] = 1
    p = shifted / col_sums

    k = 1.0 / np.log(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -k * np.nansum(p * np.log(p + 1e-30), axis=0)

    d = np.maximum(1.0 - H, 0)
    total = d.sum()
    if total > 0:
        return d / total
    return np.ones(m) / m


def pca_weights(norm_matrix: np.ndarray) -> np.ndarray:
    """Compute weights from first principal component loadings.

    Parameters
    ----------
    norm_matrix : np.ndarray
        Normalized decision matrix.

    Returns
    -------
    np.ndarray
        Weights per criterion.
    """
    n, m = norm_matrix.shape
    if n <= m or m <= 1:
        return np.ones(m) / m

    std = norm_matrix.std(axis=0)
    std[std == 0] = 1
    standardized = (norm_matrix - norm_matrix.mean(axis=0)) / std

    # SVD-based PCA (no sklearn dependency)
    _, _, Vt = np.linalg.svd(standardized, full_matrices=False)
    loadings = np.abs(Vt[0])
    total = loadings.sum()
    if total > 0:
        return loadings / total
    return np.ones(m) / m

"""Analysis modules for wind resource assessment."""

from .mcda import compute_mcda_scores, entropy_weights, pca_weights

__all__ = [
    "compute_mcda_scores",
    "entropy_weights",
    "pca_weights",
]

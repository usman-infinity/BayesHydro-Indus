"""Spectral band indices and an exact-SVD PCA feature extractor."""

from __future__ import annotations

import numpy as np


class SpectralFeatureExtractor:
    """Calculate spectral indices and reduce features using exact SVD PCA.

    Spectral inputs may be scalars, arrays, or broadcast-compatible arrays.
    PCA expects a two-dimensional array with samples in rows and features in
    columns. Undefined normalized differences are returned as NaN.
    """

    def __init__(self, variance_threshold: float = 0.95) -> None:
        if not 0 < variance_threshold <= 1:
            raise ValueError("variance_threshold must be in (0, 1]")
        self.variance_threshold = variance_threshold
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.n_components_: int | None = None

    @staticmethod
    def _normalized_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        first, second = np.broadcast_arrays(
            np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        )
        denominator = first + second
        valid = np.isfinite(first) & np.isfinite(second) & (denominator != 0)
        result = np.full(first.shape, np.nan, dtype=float)
        np.divide(first - second, denominator, out=result, where=valid)
        return result

    @classmethod
    def calculate_indices(
        cls,
        red: np.ndarray,
        nir: np.ndarray,
        green: np.ndarray,
        swir: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return element-wise NDVI, McFeeters NDWI, and NDSI."""
        return {
            "NDVI": cls._normalized_difference(nir, red),
            "NDWI": cls._normalized_difference(green, nir),
            "NDSI": cls._normalized_difference(green, swir),
        }

    def fit(self, features: np.ndarray) -> "SpectralFeatureExtractor":
        """Fit PCA with ``np.linalg.svd`` and retain the requested variance."""
        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("features must be a non-empty 2D samples-by-features array")
        if not np.isfinite(matrix).all():
            raise ValueError("features must contain only finite values")

        self.mean_ = matrix.mean(axis=0)
        centered = matrix - self.mean_
        _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
        variance = singular_values**2
        total_variance = variance.sum()
        if total_variance == 0:
            ratios = np.zeros_like(variance)
            ratios[0] = 1.0
        else:
            ratios = variance / total_variance

        count = int(np.searchsorted(np.cumsum(ratios), self.variance_threshold) + 1)
        self.n_components_ = min(count, right_vectors.shape[0])
        self.components_ = right_vectors[: self.n_components_]
        self.explained_variance_ratio_ = ratios[: self.n_components_]
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Project samples onto the fitted principal components."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("fit must be called before transform")
        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != self.mean_.shape[0]:
            raise ValueError("features must be 2D and match the fitted feature count")
        if not np.isfinite(matrix).all():
            raise ValueError("features must contain only finite values")
        return (matrix - self.mean_) @ self.components_.T

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        """Fit PCA and return the reduced feature matrix."""
        return self.fit(features).transform(features)

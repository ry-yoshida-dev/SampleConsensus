from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ..type_alias import BoolArray, Float64Array
from .model_evaluator import ModelEvaluator

GAUSSIAN_MAD_SCALE = 1.4826
SMALL_SAMPLE_CORRECTION = 5.0
INLIER_SIGMA_MULTIPLE = 2.5


@dataclass(frozen=True)
class LmedsEvaluator(ModelEvaluator):
    """
    Median of squared residuals, with Rousseeuw's robust scale for classification.

    Attributes
    ----------
    sample_size : int
        Number of rows in a minimal sample, which enters the small-sample correction of
        the scale estimate.
    """

    sample_size: int

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Median squared residual per hypothesis.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``.
        """
        return np.median(residuals * residuals, axis=1)

    @override
    def classify(self, residuals: Float64Array) -> BoolArray:
        """
        Accept the rows within ``2.5`` robust standard deviations.

        The scale is ``1.4826 * (1 + 5 / (N - m)) * sqrt(median(r^2))`` (Rousseeuw and
        Leroy, 1987): the median absolute residual converted to a Gaussian standard
        deviation, inflated for small data sets.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        BoolArray
            ``True`` for inliers, shape ``(N,)``.
        """
        return residuals <= INLIER_SIGMA_MULTIPLE * self.scale(residuals)

    @override
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Unit weight for inliers, zero for outliers.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        Float64Array
            Binary weights, shape ``(N,)``.
        """
        return self.classify(residuals).astype(np.float64)

    def scale(self, residuals: Float64Array) -> float:
        """
        Robust estimate of the inlier noise standard deviation.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        float
            Estimated standard deviation.
        """
        redundancy = max(int(residuals.shape[0]) - self.sample_size, 1)
        median_square = float(np.median(residuals * residuals))
        correction = 1.0 + SMALL_SAMPLE_CORRECTION / redundancy
        return GAUSSIAN_MAD_SCALE * correction * float(np.sqrt(median_square))

"""``LmedsEvaluator``, the bound evaluator with Rousseeuw's robust scale."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array

from ...model_evaluator import ModelEvaluator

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

        Residuals are non-negative, so squaring preserves their order: the median of the
        squares is the square of the middle residual, or the mean of the squares of the
        two middle ones for an even count. ``np.partition`` finds them in linear time
        without sorting, and only those are squared.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``.
        """
        return self._median_square(residuals)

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
        Weigh inliers one and outliers zero.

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
        median_square = float(self._median_square(residuals))
        correction = 1.0 + SMALL_SAMPLE_CORRECTION / redundancy
        return GAUSSIAN_MAD_SCALE * correction * float(np.sqrt(median_square))

    @staticmethod
    def _median_square(residuals: Float64Array) -> Float64Array:
        """
        Median of the squared residuals along the last axis.

        Parameters
        ----------
        residuals : Float64Array
            Non-negative residuals with at least one entry along the last axis.

        Returns
        -------
        Float64Array
            Median squares with the shape of ``residuals`` without its last axis.
        """
        count = int(residuals.shape[-1])
        middle = count // 2
        if count % 2 == 1:
            value = np.partition(residuals, middle, axis=-1)[..., middle]
            return value * value
        partitioned = np.partition(residuals, (middle - 1, middle), axis=-1)
        lower = partitioned[..., middle - 1]
        upper = partitioned[..., middle]
        return 0.5 * (lower * lower + upper * upper)

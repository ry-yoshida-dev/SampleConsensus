"""``LmedsEvaluator``, the bound evaluator with Rousseeuw's robust scale."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array

from .....special.chi_distribution import ChiDistribution
from ...model_evaluator import ModelEvaluator

SMALL_SAMPLE_CORRECTION = 5.0
INLIER_SIGMA_MULTIPLE = 2.5


@dataclass(frozen=True)
class LmedsEvaluator(ModelEvaluator):
    """
    Median of squared residuals, with Rousseeuw's robust scale for classification.

    Rousseeuw's constants assume a residual with one degree of freedom, the absolute
    value of a Gaussian error. A residual that is the length of a longer error is
    chi-distributed, so both constants are taken from the quantiles of its own
    distribution, which reproduce his for one degree of freedom.

    Attributes
    ----------
    sample_size : int
        Number of rows in a minimal sample, which enters the small-sample correction of
        the scale estimate.
    degrees_of_freedom : int
        Degrees of freedom of the residual, as declared by
        :attr:`~sample_consensus.ResidualCalculator.degrees_of_freedom`.
    median_scale : float
        Noise standard deviation over the median residual, ``1.4826`` for one degree of
        freedom, derived.
    inlier_multiple : float
        Largest residual of an inlier in standard deviations, ``2.5`` for one degree of
        freedom and the residual as probable for more, derived.
    """

    sample_size: int
    degrees_of_freedom: int = 1
    median_scale: float = field(init=False, repr=False)
    inlier_multiple: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        median_scale, inlier_multiple = self._constants(self.degrees_of_freedom)
        object.__setattr__(self, "median_scale", median_scale)
        object.__setattr__(self, "inlier_multiple", inlier_multiple)

    @staticmethod
    @functools.cache
    def _constants(degrees_of_freedom: int) -> tuple[float, float]:
        """
        Scale of the median residual and inlier bound of a chi distribution.

        Parameters
        ----------
        degrees_of_freedom : int
            Degrees of freedom of the residual.

        Returns
        -------
        tuple[float, float]
            ``median_scale`` and ``inlier_multiple``.
        """
        distribution = ChiDistribution(degrees_of_freedom)
        inlier_probability = ChiDistribution(1).cdf(INLIER_SIGMA_MULTIPLE)
        return (1.0 / distribution.quantile(0.5), distribution.quantile(inlier_probability))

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
        Accept the rows within ``inlier_multiple`` robust standard deviations.

        The scale is ``median_scale * (1 + 5 / (N - m)) * sqrt(median(r^2))`` (Rousseeuw
        and Leroy, 1987): the median residual converted to a Gaussian standard deviation,
        inflated for small data sets. A model that cannot explain half the rows has an
        infinite median and no scale, and accepts none.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        BoolArray
            ``True`` for inliers, shape ``(N,)``.
        """
        scale = self.scale(residuals)
        if not np.isfinite(scale):
            return np.zeros(residuals.shape, dtype=np.bool_)
        return residuals <= self.inlier_multiple * scale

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
        return self.median_scale * correction * float(np.sqrt(median_square))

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

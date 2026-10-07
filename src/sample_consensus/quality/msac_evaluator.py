from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ..type_alias import BoolArray, Float64Array
from .model_evaluator import ModelEvaluator


@dataclass(frozen=True)
class MsacEvaluator(ModelEvaluator):
    """
    Truncated quadratic loss, scaled so that an outlier costs exactly one.

    Attributes
    ----------
    threshold : float
        Residual at which the quadratic is truncated.
    """

    threshold: float

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Sum of ``min(r^2, t^2) / t^2`` per hypothesis.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``, between zero and ``N``.
        """
        normalized = np.minimum(residuals / self.threshold, 1.0)
        return np.sum(normalized * normalized, axis=1)

    @override
    def classify(self, residuals: Float64Array) -> BoolArray:
        """
        Accept the rows within the threshold.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        BoolArray
            ``residuals <= threshold``.
        """
        return residuals <= self.threshold

    @override
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Unit weight for inliers, zero for outliers.

        Least squares on the inliers is exactly the minimiser of the truncated
        quadratic once the inlier set is fixed.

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

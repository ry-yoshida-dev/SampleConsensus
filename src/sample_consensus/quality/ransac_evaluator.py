from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ..type_alias import BoolArray, Float64Array
from .model_evaluator import ModelEvaluator


@dataclass(frozen=True)
class RansacEvaluator(ModelEvaluator):
    """
    Inlier counting, with every outlier costing one.

    Attributes
    ----------
    threshold : float
        Largest residual an inlier may have.
    """

    threshold: float

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Number of outliers per hypothesis.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Outlier count per hypothesis, shape ``(K,)``.
        """
        outlier_counts: Float64Array = np.count_nonzero(residuals > self.threshold, axis=1).astype(
            np.float64
        )
        return outlier_counts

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

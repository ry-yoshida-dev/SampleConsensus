"""``ThresholdEvaluator``, the evaluators with a fixed threshold and a per-row loss."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array

from .model_evaluator import ModelEvaluator


@dataclass(frozen=True)
class ThresholdEvaluator(ModelEvaluator, ABC):
    """
    An evaluator with a fixed inlier threshold and a loss summed over rows.

    The loss of a model must be ``sum_i rho(r_i)`` with ``0 <= rho <= 1`` and
    ``rho = 1`` beyond some residual no smaller than ``threshold``, and a row is an
    inlier when its residual is within ``threshold``. Both properties make a model
    verifiable row by row: :meth:`loss` of a block of rows is a partial sum and a lower
    bound of the whole loss, so a hypothesis can be dropped as soon as it reaches the
    best loss, and each row's inlier decision is the observation
    Wald's sequential test consumes. RANSAC, MSAC and MAGSAC++ have both; LMedS, whose
    loss is a median and whose threshold depends on the model, has neither.

    Attributes
    ----------
    threshold : float
        Largest residual of an inlier, in the data's units.
    """

    threshold: float

    @override
    def classify(self, residuals: Float64Array) -> BoolArray:
        """
        Accept the rows within the threshold.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of any shape.

        Returns
        -------
        BoolArray
            ``residuals <= threshold``.
        """
        return residuals <= self.threshold

    @override
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Weigh inliers one and outliers zero.

        These are the IRLS weights of the truncated quadratic ``min(r^2, t^2)``, whose
        derivative over ``2 r`` is one inside the threshold and zero outside, and least
        squares on the inliers is exactly its minimiser once the inlier set is fixed.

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

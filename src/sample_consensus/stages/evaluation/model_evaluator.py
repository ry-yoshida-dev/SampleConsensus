"""``ModelEvaluator``, the bound interface the estimation loop calls."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import BoolArray, Float64Array


class ModelEvaluator(ABC):
    """
    Evaluates models from their residuals.

    It ranks models by loss, classifies rows into inliers and outliers, and weights rows
    for a re-fit.

    Residuals are non-negative distances in the data's own units; ``inf`` marks a row a
    model cannot explain at all.
    """

    @abstractmethod
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Objective each hypothesis is ranked by, lower being better.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``, one row per hypothesis.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``.
        """

    @abstractmethod
    def classify(self, residuals: Float64Array) -> BoolArray:
        """
        Decide which rows a model accepts.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        BoolArray
            ``True`` for inliers, shape ``(N,)``.
        """

    @abstractmethod
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Per-row weights for a weighted re-fit of one model.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        Float64Array
            Non-negative weights, shape ``(N,)``.
        """

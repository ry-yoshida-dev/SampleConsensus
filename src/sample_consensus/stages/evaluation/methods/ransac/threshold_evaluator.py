"""``RansacEvaluator``, the bound evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...threshold_evaluator import ThresholdEvaluator


@dataclass(frozen=True)
class RansacEvaluator(ThresholdEvaluator):
    """
    Inlier counting, with every outlier costing one.

    Attributes
    ----------
    threshold : float
        Largest residual an inlier may have.
    """

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Count the outliers of each hypothesis.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Outlier count per hypothesis, shape ``(K,)``.
        """
        outlier_counts: Float64Array = np.count_nonzero(residuals > self.threshold, axis=-1).astype(
            np.float64
        )
        return outlier_counts

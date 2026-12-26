"""``MsacEvaluator``, the bound evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array

from ...threshold_evaluator import ThresholdEvaluator


@dataclass(frozen=True)
class MsacEvaluator(ThresholdEvaluator):
    """
    Truncated quadratic loss, scaled so that an outlier costs exactly one.

    Attributes
    ----------
    threshold : float
        Residual at which the quadratic is truncated.
    inverse_threshold : float
        ``1 / threshold``, derived.
    """

    inverse_threshold: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        object.__setattr__(self, "inverse_threshold", 1.0 / self.threshold)

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Sum of ``min(r^2, t^2) / t^2`` per hypothesis, computed in one temporary.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``, between zero and ``N``.
        """
        normalized = np.multiply(residuals, self.inverse_threshold)
        _ = np.minimum(normalized, 1.0, out=normalized)
        _ = np.square(normalized, out=normalized)
        return np.sum(normalized, axis=-1)

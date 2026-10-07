from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TerminationCriterion:
    """
    When to stop drawing samples.

    After ``n`` samples, the chance that none was free of outliers is
    ``(1 - w^m)^n`` for an inlier ratio ``w`` and a sample size ``m``. Sampling stops once
    that falls below ``1 - confidence`` for the best inlier ratio seen so far, or at
    ``max_iterations``, whichever comes first.

    Attributes
    ----------
    confidence : float
        Required probability of having drawn at least one all-inlier sample, strictly
        between 0 and 1.
    max_iterations : int
        Hard cap on the number of samples drawn.
    """

    confidence: float = 0.99
    max_iterations: int = 10_000

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(f"confidence must lie strictly between 0 and 1, got {self.confidence}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")

    def required_iterations(self, inlier_count: int, data_count: int, sample_size: int) -> int:
        """
        Number of samples needed for the configured confidence.

        Parameters
        ----------
        inlier_count : int
            Inliers of the best model so far.
        data_count : int
            Total number of data rows.
        sample_size : int
            Rows per minimal sample.

        Returns
        -------
        int
            Sample count, between one and ``max_iterations``.
        """
        if data_count <= 0 or inlier_count < sample_size:
            return self.max_iterations
        all_inlier_probability = (inlier_count / data_count) ** sample_size
        if all_inlier_probability >= 1.0:
            return 1
        if all_inlier_probability <= 0.0:
            return self.max_iterations
        required = math.log1p(-self.confidence) / math.log1p(-all_inlier_probability)
        return max(1, min(self.max_iterations, math.ceil(required)))

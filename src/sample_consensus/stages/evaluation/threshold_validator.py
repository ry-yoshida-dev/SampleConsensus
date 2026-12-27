"""``ThresholdValidator``, validation shared by the threshold-based rules."""

from __future__ import annotations

import math


class ThresholdValidator:
    """Validation shared by every evaluator configuration that takes an inlier threshold."""

    @staticmethod
    def validate(threshold: float) -> None:
        """
        Check that a threshold is a positive finite distance.

        Parameters
        ----------
        threshold : float
            Candidate threshold.

        Raises
        ------
        ValueError
            If ``threshold`` is not positive and finite.
        """
        if not (math.isfinite(threshold) and threshold > 0.0):
            raise ValueError(f"threshold must be positive and finite, got {threshold}")

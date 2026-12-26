"""``ChiDistribution``, cumulative distribution and quantile."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .incomplete_gamma import IncompleteGamma

BISECTION_STEP_COUNT = 200


@dataclass(frozen=True)
class ChiDistribution:
    """
    Distribution of the Euclidean norm of a standard normal vector.

    A residual that is the length of an ``n``-dimensional error with independent
    unit-variance Gaussian components follows a chi distribution with ``n`` degrees of
    freedom. MAGSAC++ uses its quantile to turn a noise scale into the largest residual
    an inlier at that scale is expected to produce.

    Attributes
    ----------
    degrees_of_freedom : int
        Number of Gaussian components, at least one.
    """

    degrees_of_freedom: int

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.degrees_of_freedom < 1:
            raise ValueError(
                f"degrees_of_freedom must be at least 1, got {self.degrees_of_freedom}"
            )

    def cdf(self, value: float) -> float:
        """
        Probability that the norm does not exceed ``value``.

        Parameters
        ----------
        value : float
            Non-negative norm.

        Returns
        -------
        float
            ``P(n / 2, value^2 / 2)``.

        Raises
        ------
        ValueError
            If ``value`` is negative.
        """
        if value < 0.0:
            raise ValueError(f"value must be non-negative, got {value}")
        half_square = np.array([0.5 * value * value], dtype=np.float64)
        return float(
            IncompleteGamma.regularized_lower(0.5 * self.degrees_of_freedom, half_square)[0]
        )

    def quantile(self, probability: float) -> float:
        """
        Norm below which the given fraction of the distribution lies.

        The cumulative distribution is strictly increasing, so bisection on it converges
        to the last representable digit without needing its derivative.

        Parameters
        ----------
        probability : float
            Target probability, strictly between 0 and 1.

        Returns
        -------
        float
            Value ``q`` with ``cdf(q) == probability``.

        Raises
        ------
        ValueError
            If ``probability`` is not strictly between 0 and 1.
        """
        if not 0.0 < probability < 1.0:
            raise ValueError(f"probability must lie strictly between 0 and 1, got {probability}")
        lower_bound = 0.0
        upper_bound = math.sqrt(float(self.degrees_of_freedom)) + 1.0
        while self.cdf(upper_bound) < probability:
            lower_bound = upper_bound
            upper_bound *= 2.0
        for _ in range(BISECTION_STEP_COUNT):
            middle = 0.5 * (lower_bound + upper_bound)
            if middle in (lower_bound, upper_bound):
                break
            if self.cdf(middle) < probability:
                lower_bound = middle
            else:
                upper_bound = middle
        return 0.5 * (lower_bound + upper_bound)

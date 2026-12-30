"""``SprtDesign``, one optimal test design and its rejection probability for a good model."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

THRESHOLD_TOLERANCE = 1e-12
EXPONENT_TOLERANCE = 1e-12
# Below this gain a test cannot be told from no test in double precision.
MINIMUM_GAIN = 1e-12
MAXIMUM_STEP_COUNT = 100


@dataclass(frozen=True)
class SprtDesign:
    """
    One design of Wald's sequential probability ratio test for hypothesis verification.

    Each row is an observation: consistent with the model (an inlier) or not. A good
    model makes a row consistent with probability ``epsilon``, the inlier ratio, a bad
    one with probability ``delta``. After each observation the likelihood ratio of
    *bad* against *good* is multiplied by ``delta / epsilon`` for a consistent row and
    by ``(1 - delta) / (1 - epsilon)`` for an inconsistent one, and the model is
    rejected once it exceeds the decision threshold ``A`` (Matas and Chum, 2005). A
    model that survives every row is evaluated as usual.

    ``A`` is chosen to minimise the expected time per sample (Chum and Matas, 2008): it
    is the fixed point of ``A = K + log A`` with
    ``K = t_M C / m_S + 1``, ``C = (1 - delta) log((1 - delta) / (1 - epsilon))
    + delta log(delta / epsilon)``, ``t_M`` the cost of computing the models of one
    sample in row verifications, and ``m_S`` the average number of models per sample.
    A design with infinite ``A`` never rejects; it stands for the periods in which no
    test is possible, before the first model or while ``delta`` is not clearly
    below ``epsilon``.

    Attributes
    ----------
    inlier_ratio : float
        ``epsilon``, the inlier ratio of the best model, in ``[0, 1)``.
    false_inlier_ratio : float
        ``delta``, the probability that a bad model accepts a row, in ``(0, 1]``.
    decision_threshold : float
        ``A``, at least one, or ``inf`` for a design that never rejects.
    """

    inlier_ratio: float
    false_inlier_ratio: float
    decision_threshold: float

    @classmethod
    def optimal(
        cls,
        inlier_ratio: float,
        false_inlier_ratio: float,
        model_cost: float,
        models_per_sample: float,
    ) -> SprtDesign:
        """
        Design with the decision threshold that minimises the expected run time.

        Parameters
        ----------
        inlier_ratio : float
            ``epsilon``, above ``false_inlier_ratio`` and below one.
        false_inlier_ratio : float
            ``delta``, positive.
        model_cost : float
            ``t_M``, positive.
        models_per_sample : float
            ``m_S``, positive.

        Returns
        -------
        SprtDesign
            The optimal design, or an inactive one when the ratios are too close for a test
            to tell a good model from a bad one.

        Raises
        ------
        ValueError
            If the ratios do not satisfy ``0 < delta < epsilon < 1``.
        """
        if not 0.0 < false_inlier_ratio < inlier_ratio < 1.0:
            raise ValueError(
                "a sequential test needs 0 < delta < epsilon < 1, got "
                + f"delta={false_inlier_ratio}, epsilon={inlier_ratio}"
            )
        divergence = (1.0 - false_inlier_ratio) * math.log(
            (1.0 - false_inlier_ratio) / (1.0 - inlier_ratio)
        ) + false_inlier_ratio * math.log(false_inlier_ratio / inlier_ratio)
        gain = model_cost * divergence / models_per_sample
        if gain < MINIMUM_GAIN:
            return cls.inactive(inlier_ratio, false_inlier_ratio)
        offset = gain + 1.0
        # Newton on the convex, increasing f(A) = A - K - log A converges quadratically:
        # the start K + log K lies just below the root, the first step overshoots it,
        # and the iterates then descend onto it monotonically.
        threshold = offset + math.log(offset)
        for _ in range(MAXIMUM_STEP_COUNT):
            step = (threshold - offset - math.log(threshold)) / (1.0 - 1.0 / threshold)
            threshold -= step
            if abs(step) <= THRESHOLD_TOLERANCE * threshold:
                break
        return cls(inlier_ratio, false_inlier_ratio, threshold)

    @classmethod
    def inactive(cls, inlier_ratio: float, false_inlier_ratio: float) -> SprtDesign:
        """
        Design that never rejects, for when no test is possible.

        Parameters
        ----------
        inlier_ratio : float
            Current ``epsilon`` estimate, zero before the first model.
        false_inlier_ratio : float
            Current ``delta`` estimate.

        Returns
        -------
        SprtDesign
            Design with an infinite decision threshold.
        """
        return cls(inlier_ratio, false_inlier_ratio, math.inf)

    @property
    def is_active(self) -> bool:
        """
        Whether the design can reject a model.

        Returns
        -------
        bool
            ``True`` for a finite decision threshold.
        """
        return math.isfinite(self.decision_threshold)

    @property
    def log_decision_threshold(self) -> float:
        """
        ``log A``, the bound on the log likelihood ratio.

        Returns
        -------
        float
            Non-negative bound, ``inf`` for an inactive design.
        """
        return math.log(self.decision_threshold)

    @property
    def consistent_weight(self) -> float:
        """
        ``log(delta / epsilon)``, the log-ratio step of a consistent row.

        Returns
        -------
        float
            Negative step of an active design.
        """
        return math.log(self.false_inlier_ratio / self.inlier_ratio)

    @property
    def inconsistent_weight(self) -> float:
        """
        ``log((1 - delta) / (1 - epsilon))``, the log-ratio step of an inconsistent row.

        Returns
        -------
        float
            Positive step of an active design.
        """
        return math.log((1.0 - self.false_inlier_ratio) / (1.0 - self.inlier_ratio))

    @property
    def minimum_rejection_length(self) -> int:
        """
        Fewest rows after which an active design can reject a model.

        Returns
        -------
        int
            ``ceil(log A / log((1 - delta) / (1 - epsilon)))``, at least one.
        """
        return max(1, math.ceil(self.log_decision_threshold / self.inconsistent_weight))

    @staticmethod
    def rejection_probabilities(
        designs: Sequence[SprtDesign],
        inlier_ratio: float,
    ) -> Float64Array:
        """
        Probability that each design rejects a model whose rows are inliers at a given ratio.

        For a design ``(epsilon_i, delta_i, A_i)`` facing a model whose rows are
        consistent with probability ``epsilon``, Wald's approximation gives the
        rejection probability ``A_i^(-h)``, where ``h`` is the positive root of
        ``epsilon (delta_i / epsilon_i)^h + (1 - epsilon) ((1 - delta_i) /
        (1 - epsilon_i))^h = 1``. The left side is convex in ``h`` and equals one at
        zero, so a positive root exists exactly when its slope there is negative;
        otherwise ``h = 0`` and the design rejects such a model with certainty. The root
        is found by Newton's method from the right, where convexity makes the iteration
        decrease monotonically onto it, for every design at once.

        Parameters
        ----------
        designs : Sequence[SprtDesign]
            Designs, inactive ones included.
        inlier_ratio : float
            ``epsilon`` of the model, in ``[0, 1]``.

        Returns
        -------
        Float64Array
            Rejection probability per design, zero for inactive designs, shape
            ``(len(designs),)``.
        """
        probabilities = np.zeros(len(designs), dtype=np.float64)
        active = [design for design in designs if design.is_active]
        if not active:
            return probabilities
        ratio = min(max(inlier_ratio, 0.0), 1.0 - EXPONENT_TOLERANCE)
        consistent = np.array([design.consistent_weight for design in active])
        inconsistent = np.array([design.inconsistent_weight for design in active])
        log_thresholds = np.array([design.log_decision_threshold for design in active])
        is_rooted = ratio * consistent + (1.0 - ratio) * inconsistent < 0.0
        exponent = np.zeros_like(consistent)
        if ratio > 0.0 and bool(np.any(is_rooted)):
            rooted_consistent = consistent[is_rooted]
            rooted_inconsistent = inconsistent[is_rooted]
            current = -math.log1p(-ratio) / rooted_inconsistent
            for _ in range(MAXIMUM_STEP_COUNT):
                consistent_term = ratio * np.exp(current * rooted_consistent)
                inconsistent_term = (1.0 - ratio) * np.exp(current * rooted_inconsistent)
                value = consistent_term + inconsistent_term - 1.0
                slope = (
                    consistent_term * rooted_consistent + inconsistent_term * rooted_inconsistent
                )
                step = value / slope
                current = current - step
                if bool(np.all(np.abs(step) <= EXPONENT_TOLERANCE * current)):
                    break
            exponent[is_rooted] = current
        is_active = np.array([design.is_active for design in designs])
        probabilities[is_active] = np.exp(-exponent * log_thresholds)
        return probabilities

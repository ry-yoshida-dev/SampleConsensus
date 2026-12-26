"""``TerminationCriterion``, the confidence target, iteration cap and sample bounds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .rejection_history import RejectionHistory


@dataclass(frozen=True)
class TerminationCriterion:
    """
    When to stop drawing samples.

    A sample of ``m`` rows drawn without replacement from ``n`` rows of which ``I`` are
    inliers is all-inlier with probability ``P = prod_(j < m) (I - j) / (n - j)``. After
    ``k`` samples the chance that none was, ``(1 - P)^k``, must fall below
    ``1 - confidence`` for the best model so far. When verification may discard a good
    model, ``P`` is discounted by the chance of keeping it, design by design, as
    :class:`~sample_consensus.RejectionHistory` describes. Sampling stops at the bound,
    or at ``max_iterations``, whichever comes first.

    Attributes
    ----------
    confidence : float
        Required probability of having drawn and kept at least one all-inlier sample,
        strictly between 0 and 1.
    max_iterations : int
        Hard cap on the number of samples drawn.
    """

    confidence: float = 0.99
    max_iterations: int = 10_000

    def __post_init__(self) -> None:
        """Validate the fields."""
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(f"confidence must lie strictly between 0 and 1, got {self.confidence}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")

    @staticmethod
    def all_inlier_probability(
        inlier_counts: Float64Array,
        pool_sizes: Float64Array,
        sample_size: int,
    ) -> Float64Array:
        """
        Probability that a sample drawn without replacement holds only inliers.

        Parameters
        ----------
        inlier_counts : Float64Array
            Inliers ``I`` in each pool, any shape.
        pool_sizes : Float64Array
            Rows ``n`` in each pool, broadcastable against ``inlier_counts``, each at
            least ``sample_size``.
        sample_size : int
            Rows per sample, ``m``.

        Returns
        -------
        Float64Array
            ``prod_(j < m) max(I - j, 0) / (n - j)``, in ``[0, 1]``.
        """
        inliers = np.asarray(inlier_counts, dtype=np.float64)
        pools = np.asarray(pool_sizes, dtype=np.float64)
        probability = np.ones(np.broadcast_shapes(inliers.shape, pools.shape))
        for offset in range(sample_size):
            probability *= np.maximum(inliers - offset, 0.0) / (pools - offset)
        return probability

    def remaining_iterations(
        self,
        all_inlier_probability: Float64Array,
        drawn_counts: Float64Array,
        rejection: RejectionHistory,
    ) -> Float64Array:
        """
        Count the samples still needed for the configured confidence, pool by pool.

        Each of the ``s`` samples already drawn from a pool was verified under one
        design ``i`` of the rejection history, which keeps a good model with probability
        ``1 - alpha_i``, and further samples will be verified under the design in use.
        The confidence is reached once ``prod_j (1 - P (1 - alpha_j)) <= 1 - confidence``
        over all samples ``j`` (Chum and Matas, 2008). Which design verified each of the
        ``s`` samples is only known when they are all the samples drawn so far; for a
        smaller pool they are attributed to the least reliable designs first, which can
        only over-estimate what remains. Samples the history does not cover were
        verified exactly. An empty history and ``s = 0`` give the standard
        ``log(1 - confidence) / log(1 - P)``.

        Parameters
        ----------
        all_inlier_probability : Float64Array
            ``P`` per pool, shape ``(Q,)``.
        drawn_counts : Float64Array
            ``s``, the samples drawn so far whose rows all lie in each pool, shape
            ``(Q,)``.
        rejection : RejectionHistory
            Samples verified and rejection probability per design.

        Returns
        -------
        Float64Array
            Further samples needed per pool, shape ``(Q,)``, non-negative and possibly
            ``inf``.
        """
        probability = np.clip(np.asarray(all_inlier_probability, dtype=np.float64), 0.0, 1.0)
        drawn = np.asarray(drawn_counts, dtype=np.float64)
        order = np.argsort(-rejection.rejection_probabilities, kind="stable")
        capacities = rejection.sample_counts[order].astype(np.float64)
        keep = 1.0 - rejection.rejection_probabilities[order]
        attributed = np.clip(
            drawn[:, np.newaxis] - (np.cumsum(capacities) - capacities), 0.0, capacities
        )
        exact = drawn - np.sum(attributed, axis=-1)
        acceptance = probability * (1.0 - rejection.current_rejection_probability)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_miss = np.sum(
                np.where(
                    attributed > 0.0,
                    attributed * np.log1p(-probability[:, np.newaxis] * keep),
                    0.0,
                ),
                axis=-1,
            ) + np.where(exact > 0.0, exact * np.log1p(-probability), 0.0)
            remaining = (np.log1p(-self.confidence) - log_miss) / np.log1p(-acceptance)
        # A nan is inf / inf: the samples drawn already reached the confidence.
        return np.where(
            acceptance > 0.0,
            np.maximum(np.nan_to_num(remaining, nan=0.0, posinf=np.inf), 0.0),
            np.inf,
        )

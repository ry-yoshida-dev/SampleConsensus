"""``BinomialTail``, critical counts of a binomial upper tail."""

from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray

from .chi_distribution import ChiDistribution

EXACT_TRIAL_LIMIT = 512


class BinomialTail:
    """Critical counts of a binomial distribution's upper tail."""

    @staticmethod
    def critical_counts(
        trials: IndexArray,
        probability: float,
        significance: float,
    ) -> Float64Array:
        """
        Smallest count whose upper tail is less likely than ``significance``.

        For ``X ~ Bin(t, p)`` this is the least ``j`` with ``P(X >= j) < significance``.
        Up to 512 trials the tail is summed exactly from the probability mass function,
        built in log space for all trial counts at once; beyond that the normal
        approximation with continuity correction is accurate to within one count.

        Parameters
        ----------
        trials : IndexArray
            Non-negative trial counts ``t``, any shape.
        probability : float
            Success probability ``p``, strictly between 0 and 1.
        significance : float
            Tail probability to fall below, strictly between 0 and 1.

        Returns
        -------
        Float64Array
            Critical counts with the shape of ``trials``.
        """
        counts = np.asarray(trials, dtype=np.intp)
        critical = np.empty(counts.shape, dtype=np.float64)
        is_exact = counts <= EXACT_TRIAL_LIMIT
        if bool(np.any(is_exact)):
            table = BinomialTail._exact_table(
                int(np.max(counts[is_exact])), probability, significance
            )
            critical[is_exact] = table[counts[is_exact]]
        large = counts[~is_exact].astype(np.float64)
        score = ChiDistribution(1).quantile(1.0 - 2.0 * significance)
        critical[~is_exact] = np.ceil(
            large * probability + score * np.sqrt(large * probability * (1.0 - probability)) + 0.5
        )
        return critical

    @staticmethod
    def _exact_table(limit: int, probability: float, significance: float) -> Float64Array:
        """
        Exact critical counts for every trial count up to ``limit``.

        Parameters
        ----------
        limit : int
            Largest trial count.
        probability : float
            Success probability.
        significance : float
            Tail probability to fall below.

        Returns
        -------
        Float64Array
            Critical count per trial count, shape ``(limit + 1,)``.
        """
        trial_axis = np.arange(limit + 1)[:, np.newaxis]
        count_axis = np.arange(limit + 2)[np.newaxis, :]
        log_factorials = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, limit + 2)))])
        is_possible = count_axis <= trial_axis
        failures = np.clip(trial_axis - count_axis, 0, None)
        log_mass = (
            log_factorials[trial_axis]
            - log_factorials[np.minimum(count_axis, limit + 1)]
            - log_factorials[failures]
            + count_axis * np.log(probability)
            + failures * np.log1p(-probability)
        )
        mass = np.where(is_possible, np.exp(log_mass), 0.0)
        upper_tail = np.cumsum(mass[:, ::-1], axis=1)[:, ::-1]
        return np.argmax(upper_tail < significance, axis=1).astype(np.float64)

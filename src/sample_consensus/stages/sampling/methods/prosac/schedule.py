"""``ProsacSchedule``, the growth schedule and non-randomness thresholds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from array_type import Float64Array

from .....special.binomial_tail import BinomialTail

CACHE_SIZE = 64


@dataclass(frozen=True, eq=False)
class ProsacSchedule:
    """
    The run-independent tables of PROSAC for one population and configuration.

    Out of ``T_N`` uniform samples, ``T_n = T_N * C(n, m) / C(N, m)`` would on average
    contain only rows among the ``n`` best, and stage ``n`` draws ``ceil(T_n - T_(n-1))``
    samples. ``T_N`` is the growth horizon, but at most the number ``C(N, m)`` of distinct
    samples: beyond it every stage would repeat its few samples, and a small data set
    would spend its whole run on the best-ranked rows. The cumulative stage boundaries
    ``T'_n`` and the smallest non-random inlier count of every pool depend only on the
    population, the sample size and the sampler's configuration, so they are built once
    per such combination and shared by every run, read-only. The inlier counts serve only
    the termination by a non-random pool, so they are computed on first use: their
    binomial tails cost more than the rest of a short run.

    Attributes
    ----------
    pool_sizes : Float64Array
        ``n = m .. N``.
    stage_boundaries : Float64Array
        ``T'_n`` for ``n = m .. N``: the last iteration, counted from one, of stage
        ``n``.
    sample_size : int
        Rows per sample ``m``.
    chance_consistency : float
        Probability that a row is consistent with a wrong model.
    significance : float
        Largest acceptable probability that a pool's support arose by chance.
    """

    pool_sizes: Float64Array
    stage_boundaries: Float64Array
    sample_size: int
    chance_consistency: float
    significance: float

    @cached_property
    def minimum_inliers(self) -> Float64Array:
        """
        Return the smallest non-random inlier count of every pool, read-only.

        It is the smallest inlier count among the ``n`` best rows that a wrong model
        would reach with probability below ``significance``, for ``n = m .. N``.
        """
        trials = np.arange(len(self.pool_sizes), dtype=np.intp)
        minimum_inliers = self.sample_size + BinomialTail.critical_counts(
            trials, self.chance_consistency, self.significance
        )
        minimum_inliers.setflags(write=False)
        return minimum_inliers

    @staticmethod
    @lru_cache(maxsize=CACHE_SIZE)
    def build(
        population: int,
        sample_size: int,
        growth_horizon: int,
        chance_consistency: float,
        significance: float,
    ) -> ProsacSchedule:
        """
        Tables for one configuration, cached across runs.

        Parameters
        ----------
        population : int
            Number of data rows ``N``, at least ``sample_size``.
        sample_size : int
            Rows per sample ``m``.
        growth_horizon : int
            Largest ``T_N``.
        chance_consistency : float
            Probability that a row is consistent with a wrong model.
        significance : float
            Largest acceptable probability that a pool's support arose by chance.

        Returns
        -------
        ProsacSchedule
            The read-only tables.
        """
        pool_sizes = np.arange(sample_size, population + 1, dtype=np.float64)
        offsets = np.arange(sample_size, dtype=np.float64)
        horizon = min(growth_horizon, math.comb(population, sample_size))
        expected_counts = horizon * np.prod(
            (pool_sizes[:, np.newaxis] - offsets) / (population - offsets),
            axis=1,
        )
        increments = np.ceil(np.diff(expected_counts))
        stage_boundaries = 1.0 + np.concatenate([[0.0], np.cumsum(increments)])
        for table in (pool_sizes, stage_boundaries):
            table.setflags(write=False)
        return ProsacSchedule(
            pool_sizes=pool_sizes,
            stage_boundaries=stage_boundaries,
            sample_size=sample_size,
            chance_consistency=chance_consistency,
            significance=significance,
        )

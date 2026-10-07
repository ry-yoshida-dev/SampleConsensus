from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler

from ...termination import TerminationCriterion
from ...type_alias import BoolArray, Float64Array, IndexArray
from ..binomial_tail import BinomialTail
from ..sample_stream import SampleStream


@dataclass
class ProsacStream(SampleStream):
    """
    Stream drawing samples from a pool of top-ranked rows that grows over time.

    Out of ``T_N`` uniform samples, ``T_n = T_N * C(n, m) / C(N, m)`` would on average
    contain only rows among the ``n`` best. PROSAC draws the samples that do so first,
    and in order of ``n``: the ``ceil(T_n - T_(n-1))`` samples of stage ``n`` each
    contain row ``n`` and ``m - 1`` rows drawn from the ``n - 1`` better ones. The
    cumulative stage boundaries ``T'_n`` are computed once, so a batch looks up the stage
    of each of its iterations with one ``searchsorted``. Once every row has entered the
    pool the stream falls back to uniform sampling.

    Termination follows the paper's two conditions. *Maximality*: for every pool size
    ``n`` the standard bound is evaluated with the inlier ratio among the ``n`` best rows
    rather than among all of them, and ``n`` may end the run once that many samples have
    been drawn from within the pool — which happens only if stage ``n`` lasts long
    enough, ``k_n <= T'_n``. *Non-randomness*: ``n`` qualifies only if its inlier count
    is implausible for a wrong model, under which each row beyond the minimal sample is
    consistent with probability ``chance_consistency``. Without the second condition a
    model fitted to the top ``m`` rows, supported by the next one, would end the run at
    once.

    Attributes
    ----------
    ordering : IndexArray
        Row indices from best to worst, shape ``(N,)``.
    sample_size : int
        Number of rows per sample, ``m``.
    growth_horizon : int
        ``T_N``, the number of samples over which the pool grows to all rows.
    index_sampler : BatchIndexSampler
        Batched sampling without replacement.
    chance_consistency : float
        Probability that a row is consistent with a wrong model.
    significance : float
        Largest acceptable probability that a pool's support arose by chance.
    stage_boundaries : Float64Array
        ``T'_n`` for ``n = m .. N``.
    minimum_inliers : Float64Array
        Smallest inlier count that is not plausibly random, for ``n = m .. N``.
    iteration : int
        Number of samples drawn so far.
    """

    ordering: IndexArray
    sample_size: int
    growth_horizon: int
    index_sampler: BatchIndexSampler
    chance_consistency: float
    significance: float
    stage_boundaries: Float64Array = field(init=False)
    minimum_inliers: Float64Array = field(init=False)
    iteration: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        population = int(self.ordering.shape[0])
        pool_sizes = np.arange(self.sample_size, population + 1, dtype=np.float64)
        offsets = np.arange(self.sample_size, dtype=np.float64)
        expected_counts = self.growth_horizon * np.prod(
            (pool_sizes[:, np.newaxis] - offsets) / (population - offsets),
            axis=1,
        )
        increments = np.ceil(np.diff(expected_counts))
        self.stage_boundaries = 1.0 + np.concatenate([[0.0], np.cumsum(increments)])
        trials = np.arange(population - self.sample_size + 1, dtype=np.intp)
        self.minimum_inliers = self.sample_size + BinomialTail.critical_counts(
            trials, self.chance_consistency, self.significance
        )

    @override
    def sample(self, count: int) -> IndexArray:
        """
        Sample the next batch of progressive samples.

        Parameters
        ----------
        count : int
            Number of samples in the batch.

        Returns
        -------
        IndexArray
            Row indices with shape ``(count, sample_size)``.
        """
        population = int(self.ordering.shape[0])
        iterations = np.arange(self.iteration + 1, self.iteration + count + 1, dtype=np.float64)
        self.iteration += count
        is_progressive = iterations <= self.stage_boundaries[-1]
        pool_sizes = self.sample_size + np.searchsorted(
            self.stage_boundaries, iterations[is_progressive], side="left"
        ).astype(np.intp)
        positions = np.empty((count, self.sample_size), dtype=np.intp)
        positions[is_progressive, : self.sample_size - 1] = self.index_sampler.sample(
            pool_sizes - 1, self.sample_size - 1
        )
        positions[is_progressive, self.sample_size - 1] = pool_sizes - 1
        uniform_count = int(np.count_nonzero(~is_progressive))
        positions[~is_progressive] = self.index_sampler.sample(
            np.full(uniform_count, population, dtype=np.intp),
            self.sample_size,
        )
        return self.ordering[positions]

    @override
    def required_iterations(self, is_inlier: BoolArray, termination: TerminationCriterion) -> int:
        """
        Smallest bound over the pool sizes that satisfy both PROSAC conditions.

        Parameters
        ----------
        is_inlier : BoolArray
            Inlier mask of the best model so far, shape ``(N,)``.
        termination : TerminationCriterion
            Confidence target and iteration cap.

        Returns
        -------
        int
            Sample count, between one and ``termination.max_iterations``.
        """
        population = int(self.ordering.shape[0])
        ranked_inliers = np.cumsum(is_inlier[self.ordering])[self.sample_size - 1 :]
        pool_sizes = np.arange(self.sample_size, population + 1, dtype=np.float64)
        all_inlier_probability = (ranked_inliers / pool_sizes) ** self.sample_size
        with np.errstate(divide="ignore"):
            bounds = np.maximum(
                np.ceil(np.log1p(-termination.confidence) / np.log1p(-all_inlier_probability)),
                1.0,
            )
        is_eligible = (
            (ranked_inliers >= self.sample_size)
            & (ranked_inliers >= self.minimum_inliers)
            & (bounds <= self.stage_boundaries)
        )
        uniform_bound = termination.required_iterations(
            int(ranked_inliers[-1]), population, self.sample_size
        )
        if not bool(np.any(is_eligible)):
            return uniform_bound
        return min(uniform_bound, int(np.min(bounds[is_eligible])))

"""``ProsacStream``, the growing pool and its termination."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler
from array_type import BoolArray, IndexArray

from ....termination.criterion import TerminationCriterion
from ....termination.rejection_history import RejectionHistory
from ...sample_stream import SampleStream
from .schedule import ProsacSchedule
from .termination import ProsacTermination


@dataclass
class ProsacStream(SampleStream):
    """
    Stream drawing samples from a pool of top-ranked rows that grows on PROSAC's schedule.

    While the pool grows, the samples of stage ``n`` each contain row ``n`` and
    ``m - 1`` rows drawn from the ``n - 1`` better ones, in the order and number
    :class:`~sample_consensus.stages.sampling.ProsacSchedule` prescribes; a batch looks up the
    stage of each of its iterations with one ``searchsorted``. Once every row has entered
    the pool the stream falls back to uniform sampling.

    With :attr:`ProsacTermination.FULL_SET` the run ends at RANSAC's bound for all ``N``
    rows, counting every sample drawn, and the pool never stops growing.

    With :attr:`ProsacTermination.NON_RANDOM_POOL` termination follows Chum and Matas
    (2005). For every pool size ``n`` the bound ``k_n`` is evaluated with the inlier
    ratio among the ``n`` best rows rather than among all of them. Pool ``n`` qualifies
    only if its inlier count is implausible for a wrong model, under which each row
    beyond the minimal sample is consistent with probability ``chance_consistency``
    (*non-randomness*); otherwise a model fitted to the top ``m`` rows, supported by the
    next one, would end the run at once. The full set of rows is exempt, so the stream
    never needs more samples than RANSAC would. Among the qualifying pools, ``n*`` is
    the one with the fewest samples still missing, ``k_n - s_n``, where ``s_n`` counts
    the samples drawn so far whose rows all rank among the ``n`` best (*maximality*).
    The pool then stops growing: every further sample is drawn uniformly from the ``n*``
    best rows, so each counts towards ``s_n*``, and the run ends once
    ``s_n* >= k_n*``. A better model may select another ``n*``. Should a better model
    select no non-random pool after one was fixed, the pool is released to all ``N``
    rows rather than resuming its growth, which the samples drawn meanwhile did not
    follow.

    Attributes
    ----------
    ordering : IndexArray
        Row indices from best to worst, shape ``(N,)``.
    sample_size : int
        Number of rows per sample, ``m``.
    index_sampler : BatchIndexSampler
        Batched sampling without replacement.
    schedule : ProsacSchedule
        Growth schedule and non-randomness thresholds.
    termination : ProsacTermination
        When enough samples have been drawn.
    iteration : int
        Number of samples drawn so far.
    fixed_pool_size : int | None
        ``n*`` once termination has selected a non-random pool, ``N`` once such a pool
        was released, ``None`` while the pool still grows; always ``None`` under
        :attr:`ProsacTermination.FULL_SET`.
    worst_rank_counts : IndexArray
        Number of samples drawn so far whose worst-ranked row has each rank, shape
        ``(N,)``; its cumulative sum is ``s_n``.
    """

    ordering: IndexArray
    sample_size: int
    index_sampler: BatchIndexSampler
    schedule: ProsacSchedule
    termination: ProsacTermination
    iteration: int = field(init=False, default=0)
    fixed_pool_size: int | None = field(init=False, default=None)
    worst_rank_counts: IndexArray = field(init=False)

    def __post_init__(self) -> None:
        """Validate the fields."""
        self.worst_rank_counts = np.zeros(self.ordering.shape[0], dtype=np.intp)

    @override
    def sample(self, count: int) -> IndexArray:
        """
        Sample the next batch of progressive samples, or of samples from the fixed pool.

        Parameters
        ----------
        count : int
            Number of samples in the batch.

        Returns
        -------
        IndexArray
            Row indices with shape ``(count, sample_size)``.
        """
        if self.fixed_pool_size is None:
            positions = self._progressive_positions(count)
        else:
            positions = self.index_sampler.sample(
                np.full(count, self.fixed_pool_size, dtype=np.intp), self.sample_size
            )
        self.iteration += count
        # Every row of positions is sorted ascending, so its last entry is its worst rank.
        self.worst_rank_counts += np.bincount(
            positions[:, -1], minlength=self.worst_rank_counts.shape[0]
        )
        return self.ordering[positions]

    @override
    def update(
        self,
        is_inlier: BoolArray,
        termination: TerminationCriterion,
        rejection: RejectionHistory,
    ) -> int:
        """
        Return the samples the run needs, as the termination of the stream decides.

        Under :attr:`ProsacTermination.NON_RANDOM_POOL` this selects ``n*`` and fixes
        the pool to it. The designs of a sequential test no longer in use are then merged
        into the least reliable of them
        (:meth:`~sample_consensus.RejectionHistory.coarsened`), which keeps termination
        linear in the number of pools and can only lengthen the run.

        Parameters
        ----------
        is_inlier : BoolArray
            Inlier mask of the best model so far, shape ``(N,)``.
        termination : TerminationCriterion
            Confidence target and iteration cap.
        rejection : RejectionHistory
            How verification has discarded good models so far.

        Returns
        -------
        int
            Total sample count, between one and ``termination.max_iterations``.
        """
        match self.termination:
            case ProsacTermination.FULL_SET:
                missing = self._full_set_missing(is_inlier, termination, rejection)
            case ProsacTermination.NON_RANDOM_POOL:
                missing = self._non_random_pool_missing(is_inlier, termination, rejection)
        return max(1, int(min(self.iteration + missing, termination.max_iterations)))

    def _full_set_missing(
        self,
        is_inlier: BoolArray,
        termination: TerminationCriterion,
        rejection: RejectionHistory,
    ) -> float:
        """
        Count the samples still missing for RANSAC's bound over every row.

        Every sample drawn lies among the ``N`` rows, so all of them count.

        Parameters
        ----------
        is_inlier : BoolArray
            Inlier mask of the best model so far, shape ``(N,)``.
        termination : TerminationCriterion
            Confidence target and iteration cap.
        rejection : RejectionHistory
            How verification has discarded good models so far.

        Returns
        -------
        float
            Further samples needed, non-negative and possibly ``inf``.
        """
        probability = TerminationCriterion.all_inlier_probability(
            np.array([np.count_nonzero(is_inlier)], dtype=np.float64),
            np.array([self.ordering.shape[0]], dtype=np.float64),
            self.sample_size,
        )
        remaining = termination.remaining_iterations(
            probability, np.array([self.iteration], dtype=np.float64), rejection
        )
        return float(np.ceil(remaining[0]))

    def _non_random_pool_missing(
        self,
        is_inlier: BoolArray,
        termination: TerminationCriterion,
        rejection: RejectionHistory,
    ) -> float:
        """
        Count the samples still missing in the pool ``n*``, which this fixes or releases.

        Parameters
        ----------
        is_inlier : BoolArray
            Inlier mask of the best model so far, shape ``(N,)``.
        termination : TerminationCriterion
            Confidence target and iteration cap.
        rejection : RejectionHistory
            How verification has discarded good models so far.

        Returns
        -------
        float
            Further samples needed, non-negative and possibly ``inf``.
        """
        ranked_inliers = np.cumsum(is_inlier[self.ordering])[self.sample_size - 1 :].astype(
            np.float64
        )
        probabilities = TerminationCriterion.all_inlier_probability(
            ranked_inliers, self.schedule.pool_sizes, self.sample_size
        )
        drawn_inside = np.cumsum(self.worst_rank_counts)[self.sample_size - 1 :].astype(np.float64)
        missing = np.ceil(
            termination.remaining_iterations(probabilities, drawn_inside, rejection.coarsened())
        )
        is_non_random = ranked_inliers >= self.schedule.minimum_inliers
        is_qualified = is_non_random.copy()
        is_qualified[-1] = True
        qualified_missing = np.where(is_qualified, missing, np.inf)
        selected = int(np.argmin(qualified_missing))
        if qualified_missing[selected] == np.inf:
            # No pool can ever confirm the model, so fall back on the full set's bound.
            selected = int(missing.shape[0] - 1)
        if bool(is_non_random[selected]):
            self.fixed_pool_size = self.sample_size + selected
        elif self.fixed_pool_size is not None:
            # Samples drawn from a fixed pool did not follow the schedule, so growth
            # cannot resume where the iteration count says; sample every row instead.
            self.fixed_pool_size = int(self.ordering.shape[0])
        return float(missing[selected])

    def _progressive_positions(self, count: int) -> IndexArray:
        """
        Ranks of the next progressive samples, with uniform samples past the horizon.

        Parameters
        ----------
        count : int
            Number of samples.

        Returns
        -------
        IndexArray
            Ranks with shape ``(count, sample_size)``, each row sorted ascending.
        """
        population = int(self.ordering.shape[0])
        iterations = np.arange(self.iteration + 1, self.iteration + count + 1, dtype=np.float64)
        stage_boundaries = self.schedule.stage_boundaries
        is_progressive = iterations <= stage_boundaries[-1]
        pool_sizes = self.sample_size + np.searchsorted(
            stage_boundaries, iterations[is_progressive], side="left"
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
        return positions

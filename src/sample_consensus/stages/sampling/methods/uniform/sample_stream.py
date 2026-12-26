"""``UniformStream``, uniform draws with the standard termination bound."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler
from array_type import BoolArray, IndexArray

from ....termination.criterion import TerminationCriterion
from ....termination.rejection_history import RejectionHistory
from ...sample_stream import SampleStream


@dataclass
class UniformStream(SampleStream):
    """
    Stream drawing every sample uniformly from all rows.

    Attributes
    ----------
    population : int
        Number of data rows.
    sample_size : int
        Number of rows per sample.
    index_sampler : BatchIndexSampler
        Batched sampling without replacement.
    iteration : int
        Number of samples drawn so far.
    """

    population: int
    sample_size: int
    index_sampler: BatchIndexSampler
    iteration: int = field(init=False, default=0)

    @override
    def sample(self, count: int) -> IndexArray:
        """
        Sample the next batch of uniform samples.

        Parameters
        ----------
        count : int
            Number of samples in the batch.

        Returns
        -------
        IndexArray
            Row indices with shape ``(count, sample_size)``.
        """
        self.iteration += count
        return self.index_sampler.sample(
            np.full(count, self.population, dtype=np.intp),
            self.sample_size,
        )

    @override
    def update(
        self,
        is_inlier: BoolArray,
        termination: TerminationCriterion,
        rejection: RejectionHistory,
    ) -> int:
        """
        Bound from the inlier count over all rows.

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
        probability = TerminationCriterion.all_inlier_probability(
            np.array([np.count_nonzero(is_inlier)], dtype=np.float64),
            np.array([self.population], dtype=np.float64),
            self.sample_size,
        )
        remaining = termination.remaining_iterations(
            probability, np.array([self.iteration], dtype=np.float64), rejection
        )
        return max(1, int(min(self.iteration + np.ceil(remaining[0]), termination.max_iterations)))

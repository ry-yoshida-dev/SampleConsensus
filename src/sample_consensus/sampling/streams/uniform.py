from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler

from ...termination import TerminationCriterion
from ...type_alias import BoolArray, IndexArray
from ..sample_stream import SampleStream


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
    """

    population: int
    sample_size: int
    index_sampler: BatchIndexSampler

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
        return self.index_sampler.sample(
            np.full(count, self.population, dtype=np.intp),
            self.sample_size,
        )

    @override
    def required_iterations(self, is_inlier: BoolArray, termination: TerminationCriterion) -> int:
        """
        Standard bound from the inlier ratio over all rows.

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
        return termination.required_iterations(
            int(np.count_nonzero(is_inlier)), self.population, self.sample_size
        )

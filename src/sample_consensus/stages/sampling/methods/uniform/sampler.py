"""``UniformSampler``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler
from array_type import IndexArray

from ...method import SamplerMethod
from ...sample_stream import SampleStream
from ...sampler import Sampler
from .sample_stream import UniformStream


@dataclass(frozen=True)
class UniformSampler(Sampler, method=SamplerMethod.UNIFORM):
    """
    Classic RANSAC sampling: every subset of rows is equally likely.

    The ranking of the rows does not matter to it.
    """

    @override
    def start(
        self,
        ordering: IndexArray,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin uniform sampling.

        Parameters
        ----------
        ordering : IndexArray
            Permutation of the row indices; only its length is used.
        sample_size : int
            Number of rows per sample.
        generator : np.random.Generator
            Source of randomness.

        Returns
        -------
        SampleStream
            Stream of uniform samples.

        Raises
        ------
        ValueError
            If there are fewer rows than a sample.
        """
        population = int(ordering.shape[0])
        if population < sample_size:
            raise ValueError(f"cannot draw samples of {sample_size} from {population} data rows")
        return UniformStream(
            population=population,
            sample_size=sample_size,
            index_sampler=BatchIndexSampler(generator),
        )

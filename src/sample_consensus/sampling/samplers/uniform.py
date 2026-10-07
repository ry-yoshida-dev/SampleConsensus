from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler

from ..sample_stream import SampleStream
from ..sampler import Sampler
from ..streams.uniform import UniformStream


@dataclass(frozen=True)
class UniformSampler(Sampler):
    """
    Classic RANSAC sampling: every subset of rows is equally likely.
    """

    @override
    def start(
        self,
        population: int,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin uniform sampling.

        Parameters
        ----------
        population : int
            Number of data rows.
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
            If the population is smaller than the sample.
        """
        if population < sample_size:
            raise ValueError(f"cannot draw samples of {sample_size} from {population} data rows")
        return UniformStream(
            population=population,
            sample_size=sample_size,
            index_sampler=BatchIndexSampler(generator),
        )

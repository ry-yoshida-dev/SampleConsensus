from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .sample_stream import SampleStream


class Sampler(ABC):
    """
    Strategy for choosing which data rows form each minimal sample.
    """

    @abstractmethod
    def start(
        self,
        population: int,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin sampling for one estimation run.

        Parameters
        ----------
        population : int
            Number of data rows, at least ``sample_size``.
        sample_size : int
            Number of rows in each minimal sample.
        generator : np.random.Generator
            Source of randomness the stream draws from.

        Returns
        -------
        SampleStream
            Stream yielding batches of samples.

        Raises
        ------
        ValueError
            If the population is smaller than the sample, or if the sampler's own
            configuration does not fit this population.
        """

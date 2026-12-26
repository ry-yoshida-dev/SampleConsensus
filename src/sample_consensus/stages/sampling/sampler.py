from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from array_type import IndexArray

from .sample_stream import SampleStream


class Sampler(ABC):
    """
    Strategy for choosing which data rows form each minimal sample.
    """

    @abstractmethod
    def start(
        self,
        ordering: IndexArray,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin sampling for one estimation run.

        Parameters
        ----------
        ordering : IndexArray
            Permutation of the row indices from the most to the least reliable, shape
            ``(N,)`` with ``N`` at least ``sample_size``. Samplers that ignore the
            ranking use only its length.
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
            If there are fewer rows than a sample.
        """

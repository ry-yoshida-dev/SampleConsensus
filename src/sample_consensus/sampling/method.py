from __future__ import annotations

from enum import Enum

from array_type import IndexArray

from .sampler import Sampler
from .samplers import ProsacSampler, UniformSampler


class ConsensusSampling(Enum):
    """
    Which rows form the minimal samples of sample consensus.

    Each member builds the default configuration of its sampler; construct the sampler
    class directly to tune it further, such as the growth horizon of PROSAC.

    Attributes
    ----------
    UNIFORM : ConsensusSampling
        Samples drawn uniformly at random, ignoring any ranking of the rows.
    PROSAC : ConsensusSampling
        PROSAC (Chum and Matas, 2005): samples drawn from the most reliable rows first, such
        as matches with the best scores, widening to all of them. The model is found in the
        first samples when the ranking correlates with correctness, and the run ends at
        RANSAC's bound over every row (:attr:`ProsacTermination.FULL_SET`).
    """

    UNIFORM = "uniform"
    PROSAC = "prosac"

    @property
    def is_ranked(self) -> bool:
        """
        Whether the sampler uses a ranking of the rows.

        Returns
        -------
        bool
            True only for PROSAC.
        """
        match self:
            case ConsensusSampling.UNIFORM:
                return False
            case ConsensusSampling.PROSAC:
                return True

    def build(self, ordering: IndexArray | None = None) -> Sampler:
        """
        Return the sampler.

        Parameters
        ----------
        ordering : IndexArray | None, default None
            Permutation of the row indices from the most to the least reliable, used by
            PROSAC; None when the rows are already in that order. Ignored by uniform
            sampling.

        Returns
        -------
        Sampler
            The sampler, to pass to `SACRunner` as ``sampler``.
        """
        match self:
            case ConsensusSampling.UNIFORM:
                return UniformSampler()
            case ConsensusSampling.PROSAC:
                return ProsacSampler(ordering=ordering)

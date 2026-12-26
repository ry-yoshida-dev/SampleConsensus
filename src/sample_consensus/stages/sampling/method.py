from __future__ import annotations

from enum import Enum

from .methods import ProsacSampler, UniformSampler
from .sampler import Sampler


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
            True only for PROSAC, which draws the rows ranked first by the ``ordering``
            passed to :meth:`~sample_consensus.SACRunner.run` first.
        """
        match self:
            case ConsensusSampling.UNIFORM:
                return False
            case ConsensusSampling.PROSAC:
                return True

    def build(self) -> Sampler:
        """
        Return the default configuration of the sampler.

        Returns
        -------
        Sampler
            The sampler, to pass to `SACRunner` as ``sampler``.
        """
        match self:
            case ConsensusSampling.UNIFORM:
                return UniformSampler()
            case ConsensusSampling.PROSAC:
                return ProsacSampler()

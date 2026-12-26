"""``SamplerMethod``, the choice of sampler."""

from __future__ import annotations

from enum import Enum


class SamplerMethod(Enum):
    """
    Which rows form the minimal samples of sample consensus.

    Each member names its sampler in a config section; :meth:`Sampler.build_default`
    builds its defaults.

    Attributes
    ----------
    UNIFORM : SamplerMethod
        Samples drawn uniformly at random, ignoring any ranking of the rows.
    PROSAC : SamplerMethod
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
            case SamplerMethod.UNIFORM:
                return False
            case SamplerMethod.PROSAC:
                return True

"""``ProsacSampler``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler
from array_type import IndexArray

from ...method import SamplerMethod
from ...sample_stream import SampleStream
from ...sampler import Sampler
from .sample_stream import ProsacStream
from .schedule import ProsacSchedule
from .termination import ProsacTermination


@dataclass(frozen=True)
class ProsacSampler(Sampler, method=SamplerMethod.PROSAC):
    """
    Progressive sample consensus (Chum and Matas, 2005).

    Samples are drawn from the best-ranked rows first, so when a ranking that correlates
    with correctness is available, an all-inlier sample is usually found within a
    handful of iterations. Under the default :attr:`ProsacTermination.FULL_SET` the run
    then lasts as long as RANSAC's would, and a ranking that carries no information
    degrades it to RANSAC; :attr:`ProsacTermination.NON_RANDOM_POOL` ends it far
    earlier when the ranking is good, at the risk its members describe.

    The data need not be sorted beforehand: the ranking is passed to each run as
    ``ordering`` (:meth:`~sample_consensus.SACRunner.run`), and the inlier mask comes
    back aligned with the rows as given. The growth schedule and the
    non-randomness thresholds are cached per population and configuration, so repeated
    runs on data of one size pay for them once.

    Attributes
    ----------
    growth_horizon : int
        Number of samples over which the sampling pool grows from the minimal sample to
        all rows, or the number of distinct samples if that is smaller. Smaller values
        trust the ranking less.
    chance_consistency : float
        Probability that a row is consistent with a wrong model, used by the
        non-randomness condition for termination. It grows with the inlier threshold
        relative to the extent of the data.
    significance : float
        Largest acceptable probability that the support of a pool of top-ranked rows
        arose by chance.
    termination : ProsacTermination
        When enough samples have been drawn. ``chance_consistency`` and
        ``significance`` matter only to :attr:`ProsacTermination.NON_RANDOM_POOL`.
    """

    growth_horizon: int = 200_000
    chance_consistency: float = 0.05
    significance: float = 0.05
    termination: ProsacTermination = ProsacTermination.FULL_SET

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.growth_horizon < 1:
            raise ValueError(f"growth_horizon must be at least 1, got {self.growth_horizon}")
        for name, probability in (
            ("chance_consistency", self.chance_consistency),
            ("significance", self.significance),
        ):
            if not 0.0 < probability < 0.5:
                raise ValueError(f"{name} must lie strictly between 0 and 0.5, got {probability}")

    @override
    def start(
        self,
        ordering: IndexArray,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin progressive sampling.

        Parameters
        ----------
        ordering : IndexArray
            Permutation of the row indices from best to worst, for instance
            ``np.argsort(distances)``.
        sample_size : int
            Number of rows per sample.
        generator : np.random.Generator
            Source of randomness.

        Returns
        -------
        SampleStream
            Stream of progressive samples.

        Raises
        ------
        ValueError
            If there are fewer rows than a sample.
        """
        population = int(ordering.shape[0])
        if population < sample_size:
            raise ValueError(f"cannot draw samples of {sample_size} from {population} data rows")
        return ProsacStream(
            ordering=ordering,
            sample_size=sample_size,
            index_sampler=BatchIndexSampler(generator),
            schedule=ProsacSchedule.build(
                population,
                sample_size,
                self.growth_horizon,
                self.chance_consistency,
                self.significance,
            ),
            termination=self.termination,
        )

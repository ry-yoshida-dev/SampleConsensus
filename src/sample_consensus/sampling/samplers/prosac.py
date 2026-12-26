from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler
from array_type import IndexArray

from ..prosac_schedule import ProsacSchedule
from ..prosac_termination import ProsacTermination
from ..sample_stream import SampleStream
from ..sampler import Sampler
from ..streams.prosac import ProsacStream


@dataclass(frozen=True, eq=False)
class ProsacSampler(Sampler):
    """
    Progressive sample consensus (Chum and Matas, 2005).

    Samples are drawn from the best-ranked rows first, so when a ranking that correlates
    with correctness is available, an all-inlier sample is usually found within a
    handful of iterations. Under the default :attr:`ProsacTermination.FULL_SET` the run
    then lasts as long as RANSAC's would, and a ranking that carries no information
    degrades it to RANSAC; :attr:`ProsacTermination.NON_RANDOM_POOL` ends it far
    earlier when the ranking is good, at the risk its members describe.

    The data need not be sorted beforehand: pass the ranking as ``ordering`` and the
    inlier mask comes back aligned with the rows as given. The growth schedule and the
    non-randomness thresholds are cached per population and configuration, so repeated
    runs on data of one size pay for them once.

    Attributes
    ----------
    ordering : IndexArray | None
        Permutation of the row indices from best to worst, for instance
        ``np.argsort(distances)``. ``None`` means the rows are already sorted best
        first.
    growth_horizon : int
        Number of samples over which the sampling pool grows from the minimal sample to
        all rows. Smaller values trust the ranking less.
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

    ordering: IndexArray | None = None
    growth_horizon: int = 200_000
    chance_consistency: float = 0.05
    significance: float = 0.05
    termination: ProsacTermination = ProsacTermination.FULL_SET

    def __post_init__(self) -> None:
        if self.growth_horizon < 1:
            raise ValueError(f"growth_horizon must be at least 1, got {self.growth_horizon}")
        for name, probability in (
            ("chance_consistency", self.chance_consistency),
            ("significance", self.significance),
        ):
            if not 0.0 < probability < 0.5:
                raise ValueError(f"{name} must lie strictly between 0 and 0.5, got {probability}")
        if self.ordering is not None:
            # A private read-only copy, so the caller's later edits cannot reach it.
            ordering = np.array(self.ordering, dtype=np.intp, copy=True).reshape(-1)
            ordering.setflags(write=False)
            object.__setattr__(self, "ordering", ordering)

    @override
    def start(
        self,
        population: int,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin progressive sampling.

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
            Stream of progressive samples.

        Raises
        ------
        ValueError
            If the population is smaller than the sample, or ``ordering`` is not a
            permutation of ``range(population)``.
        """
        if population < sample_size:
            raise ValueError(f"cannot draw samples of {sample_size} from {population} data rows")
        return ProsacStream(
            ordering=self._resolved_ordering(population),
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

    def _resolved_ordering(self, population: int) -> IndexArray:
        """
        Ranking to sample by, checked against the population.

        Parameters
        ----------
        population : int
            Number of data rows.

        Returns
        -------
        IndexArray
            Permutation of ``range(population)``.

        Raises
        ------
        ValueError
            If ``ordering`` is not a permutation of ``range(population)``.
        """
        if self.ordering is None:
            return np.arange(population, dtype=np.intp)
        if self.ordering.shape[0] != population or not np.array_equal(
            np.sort(self.ordering), np.arange(population)
        ):
            raise ValueError(
                f"ordering must be a permutation of range({population}), got "
                + f"{self.ordering.shape[0]} entries"
            )
        return self.ordering

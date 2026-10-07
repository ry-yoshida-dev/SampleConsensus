from __future__ import annotations

from abc import ABC, abstractmethod

from ..termination import TerminationCriterion
from ..type_alias import BoolArray, IndexArray


class SampleStream(ABC):
    """
    Stateful source of minimal samples for one estimation run.

    A :class:`Sampler` is configuration and can be shared; a stream is what it starts
    for a single run, and may carry state from one batch to the next, as PROSAC's
    growing sampling pool does.

    The stream also decides when enough samples have been drawn, because that depends
    on how they were drawn: the standard bound assumes uniform sampling, and applied to
    PROSAC it would throw away exactly the speed-up a good ranking provides.
    """

    @abstractmethod
    def sample(self, count: int) -> IndexArray:
        """
        Sample the next batch of minimal samples.

        Parameters
        ----------
        count : int
            Number of samples in the batch.

        Returns
        -------
        IndexArray
            Row indices with shape ``(count, sample_size)``, distinct within each row.
        """

    @abstractmethod
    def required_iterations(self, is_inlier: BoolArray, termination: TerminationCriterion) -> int:
        """
        Total number of samples after which the best model so far can be accepted.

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

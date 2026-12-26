"""``SampleStream``, one run's sample source and termination bound."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import BoolArray, IndexArray

from ..termination.criterion import TerminationCriterion
from ..termination.rejection_history import RejectionHistory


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
    def update(
        self,
        is_inlier: BoolArray,
        termination: TerminationCriterion,
        rejection: RejectionHistory,
    ) -> int:
        """
        Plan the rest of the run around the best model so far.

        Called whenever the best model or the verification's rejection history changes.
        A stream may adapt its sampling to the model, as PROSAC fixes its pool to the
        size termination selects.

        Parameters
        ----------
        is_inlier : BoolArray
            Inlier mask of the best model so far, shape ``(N,)``.
        termination : TerminationCriterion
            Confidence target and iteration cap.
        rejection : RejectionHistory
            How verification has discarded good models so far.

        Returns
        -------
        int
            Total number of samples, counted from the start of the run, after which
            the best model can be accepted; between one and
            ``termination.max_iterations``.
        """

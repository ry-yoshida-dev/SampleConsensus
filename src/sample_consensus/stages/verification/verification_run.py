"""``VerificationRun``, one run's verification state."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from ...fitting.candidate import Candidate
from ..termination.rejection_history import RejectionHistory


class VerificationRun(ABC):
    """
    Per-run state of a :class:`~sample_consensus.Verifier`.

    A verifier is configuration and can be shared; a run is what it starts for one
    estimation run, and may learn from one batch to the next, as Wald's sequential test
    re-estimates its parameters.
    """

    @property
    @abstractmethod
    def design_count(self) -> int:
        """
        Number of test designs used so far.

        The rejection history changes only when a design is added, so the estimation
        loop re-plans termination when this grows.

        Returns
        -------
        int
            Zero for a verification that never rejects a good model.
        """

    @abstractmethod
    def verify(
        self,
        parameters: Float64Array,
        sample_count: int,
        best: Candidate | None,
    ) -> Candidate | None:
        """
        Find the hypothesis of a batch that beats the best model, if any.

        Parameters
        ----------
        parameters : Float64Array
            Finite model parameters of one batch, with a leading hypothesis axis of
            length ``K``, possibly zero.
        sample_count : int
            Number of minimal samples the batch was solved from.
        best : Candidate | None
            Best model so far, or ``None`` before the first.

        Returns
        -------
        Candidate | None
            A hypothesis with a lower loss than ``best``, evaluated against every row,
            or ``None`` if the batch has none that the verification kept.
        """

    @abstractmethod
    def observe_best(self, inlier_count: int) -> None:
        """
        Learn the inlier count of the hypothesis that became the best model.

        It is the count before local optimisation, since verification meets models solved
        from minimal samples.

        Parameters
        ----------
        inlier_count : int
            Number of rows the hypothesis accepts.
        """

    @abstractmethod
    def rejection_history(self, inlier_count: int) -> RejectionHistory:
        """
        How likely each design used so far was to discard a good model.

        Parameters
        ----------
        inlier_count : int
            Inlier count of the best model, whose inlier ratio stands for the true one.

        Returns
        -------
        RejectionHistory
            Samples verified and rejection probability per design.
        """

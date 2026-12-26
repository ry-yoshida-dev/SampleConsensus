"""``ExhaustiveVerificationRun``, its stateless run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Float64Array

from .....fitting.candidate import Candidate
from .....fitting.problem import FittingProblem
from ....termination.rejection_history import RejectionHistory
from ...verification_run import VerificationRun


@dataclass(frozen=True, eq=False)
class ExhaustiveVerificationRun[DataT, ModelT](VerificationRun):
    """
    Verification of every hypothesis against every row, in stacked NumPy blocks.

    Attributes
    ----------
    problem : FittingProblem[DataT, ModelT]
        Rows, residual calculator and evaluator of the run.
    """

    problem: FittingProblem[DataT, ModelT]

    @property
    @override
    def design_count(self) -> int:
        """
        No test is ever designed.

        Returns
        -------
        int
            Zero.
        """
        return 0

    @override
    def verify(
        self,
        parameters: Float64Array,
        sample_count: int,
        best: Candidate | None,
    ) -> Candidate | None:
        """
        Evaluate the whole batch and keep its best hypothesis if it beats ``best``.

        Parameters
        ----------
        parameters : Float64Array
            Finite model parameters with a leading hypothesis axis.
        sample_count : int
            Number of minimal samples of the batch. Unused.
        best : Candidate | None
            Best model so far.

        Returns
        -------
        Candidate | None
            The batch's best hypothesis if it is better than ``best``.
        """
        if parameters.shape[0] == 0:
            return None
        candidate = self.problem.best_of(parameters)
        if candidate is None or (best is not None and candidate.loss >= best.loss):
            return None
        return candidate

    @override
    def observe_best(self, inlier_count: int) -> None:
        """
        Nothing to learn: exhaustive verification has no parameters.

        Parameters
        ----------
        inlier_count : int
            Inlier count of the new best model. Unused.
        """

    @override
    def rejection_history(self, inlier_count: int) -> RejectionHistory:
        """
        No good model is ever discarded.

        Parameters
        ----------
        inlier_count : int
            Inlier count of the best model. Unused.

        Returns
        -------
        RejectionHistory
            The empty history.
        """
        return RejectionHistory.none()

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ...fitting.problem import FittingProblem
from .verification_run import VerificationRun


class Verifier(ABC):
    """
    Strategy for checking hypotheses against the data rows.

    Verification dominates the cost of a run on large data: every hypothesis meets every
    row unless the verifier can tell early that it will not win. Implementations trade
    exactness for that speed, and report what they trade through
    :meth:`VerificationRun.rejection_history`, which termination accounts for.
    """

    @abstractmethod
    def start[DataT, ModelT](
        self,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> VerificationRun:
        """
        Begin verification for one estimation run.

        Parameters
        ----------
        problem : FittingProblem[DataT, ModelT]
            Rows, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of randomness, for instance for the order rows are visited in.

        Returns
        -------
        VerificationRun
            The run's verification state.
        """

"""``ExhaustiveVerifier``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from .....fitting.problem import FittingProblem
from ...method import VerifierMethod
from ...verification_run import VerificationRun
from ...verifier import Verifier
from .verification_run import ExhaustiveVerificationRun


@dataclass(frozen=True)
class ExhaustiveVerifier(Verifier, method=VerifierMethod.EXHAUSTIVE):
    """
    Evaluate every hypothesis against every row.

    Exact, and the fastest choice on small data, where one stacked evaluation per batch
    beats the per-block bookkeeping of a sequential test. Its cost grows with the
    product of hypotheses and rows.
    """

    @override
    def start[DataT, ModelT](
        self,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> VerificationRun:
        """
        Begin exhaustive verification.

        Parameters
        ----------
        problem : FittingProblem[DataT, ModelT]
            Rows, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of randomness. Unused.

        Returns
        -------
        VerificationRun
            Stateless exhaustive verification.
        """
        return ExhaustiveVerificationRun(problem)

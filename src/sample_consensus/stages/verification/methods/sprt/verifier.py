"""``SprtVerifier``, the configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from .....fitting.problem import FittingProblem
from ....evaluation.threshold_evaluator import ThresholdEvaluator
from ...method import VerifierMethod
from ...verification_run import VerificationRun
from ...verifier import Verifier
from ..exhaustive.verification_run import ExhaustiveVerificationRun
from .verification_run import SprtVerificationRun

DEFAULT_MODEL_COST = 200.0


@dataclass(frozen=True)
class SprtVerifier(Verifier, method=VerifierMethod.SPRT):
    """
    Randomised verification by Wald's sequential probability ratio test.

    Bad hypotheses are rejected after a few dozen rows instead of all of them, and
    hypotheses that cannot beat the best model are pruned exactly as soon as their
    partial loss shows it (Matas and Chum, 2005; Chum and Matas, 2008). The test
    occasionally rejects a good model too; termination accounts for that, so a run
    draws slightly more samples but verifies each far faster. On large data this is
    the fastest verifier by an order of magnitude.

    It needs an evaluator with a fixed threshold and a per-row loss
    (:class:`~sample_consensus.ThresholdEvaluator`); with LMedS it verifies
    exhaustively.

    Attributes
    ----------
    model_cost : float
        ``t_M``: the cost of solving one minimal sample, in units of verifying one row
        against one model. Larger values make the test more cautious, rejecting fewer
        good models at the price of more rows per bad one; the default suits solvers
        costing from tens to thousands of row verifications.
    """

    model_cost: float = DEFAULT_MODEL_COST

    def __post_init__(self) -> None:
        """Validate the fields."""
        if not (math.isfinite(self.model_cost) and self.model_cost > 0.0):
            raise ValueError(f"model_cost must be positive and finite, got {self.model_cost}")

    @override
    def start[DataT, ModelT](
        self,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> VerificationRun:
        """
        Begin sequential verification, visiting the rows in a random order.

        Parameters
        ----------
        problem : FittingProblem[DataT, ModelT]
            Rows, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of the row order.

        Returns
        -------
        VerificationRun
            Sequential verification, or exhaustive verification for an evaluator
            without a fixed threshold.
        """
        evaluator = problem.evaluator
        if not isinstance(evaluator, ThresholdEvaluator):
            return ExhaustiveVerificationRun(problem)
        return SprtVerificationRun(
            problem=problem,
            evaluator=evaluator,
            model_cost=self.model_cost,
            permuted_rows=problem.rows[generator.permutation(problem.data_count)],
        )

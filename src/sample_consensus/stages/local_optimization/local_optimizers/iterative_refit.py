"""``IterativeRefitLocalOptimizer``, re-fitting while the loss decreases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ....fitting.candidate import Candidate
from ....fitting.problem import FittingProblem
from ..local_optimizer import LocalOptimizer
from ..method import LocalOptimizerMethod

DEFAULT_ITERATIONS = 5


@dataclass(frozen=True)
class IterativeRefitLocalOptimizer(LocalOptimizer, method=LocalOptimizerMethod.ITERATIVE_REFIT):
    """
    Re-fit to the evaluator's weights while the loss decreases.

    Each step fits the model to every row weighted by the evaluator at the current
    model, warm-started from it, which is iteratively reweighted least squares for the
    evaluator's loss: least squares on the inliers for the threshold rules, whose binary
    weights are those of the truncated quadratic, and sigma-consensus++ for MAGSAC++.
    A step that keeps the loss is accepted, since RANSAC's inlier count cannot tell a
    least-squares fit from the minimal model, and ends the iteration; a step that raises
    it is discarded. Cheap and deterministic;
    the default polish of the final model, and the local optimisation of LO-RANSAC.

    Attributes
    ----------
    iterations : int
        Maximum number of re-fits. Zero returns the model unchanged.
    """

    iterations: int = DEFAULT_ITERATIONS

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.iterations < 0:
            raise ValueError(f"iterations must be non-negative, got {self.iterations}")

    @override
    def optimize[DataT, ModelT](
        self,
        candidate: Candidate,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> Candidate:
        """
        Re-fit while the loss decreases.

        Parameters
        ----------
        candidate : Candidate
            Model to start from.
        problem : FittingProblem[DataT, ModelT]
            Rows, solver, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of randomness. Unused.

        Returns
        -------
        Candidate
            The refined model, never worse than ``candidate``.
        """
        best = candidate
        for _ in range(self.iterations):
            refitted = problem.refit(problem.evaluator.weights(best.residuals), best.parameters)
            if refitted is None or refitted.loss > best.loss:
                break
            is_improved = refitted.loss < best.loss
            best = refitted
            if not is_improved:
                break
        return best

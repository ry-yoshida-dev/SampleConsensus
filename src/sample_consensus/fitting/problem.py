"""``FittingProblem``, one run's rows with the parts that compute and score models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray

from ..stages.evaluation.model_evaluator import ModelEvaluator
from .candidate import Candidate
from .residual_calculator import ResidualCalculator
from .solver import Solver

RESIDUAL_BUDGET = 1 << 22


@dataclass(frozen=True, eq=False)
class FittingProblem[DataT, ModelT]:
    """
    The rows of one run, with the parts that compute and score models on them.

    Verification and local optimisation both turn parameters into scored
    :class:`~sample_consensus.Candidate` objects; this is the one place that
    does so, keeping every residual block within a memory budget and every candidate's
    residuals aligned with the input rows.

    Attributes
    ----------
    solver : Solver[DataT, ModelT]
        Computes model parameters from rows.
    residual_calculator : ResidualCalculator
        Measures the distance from rows to models.
    evaluator : ModelEvaluator
        Ranks models and classifies and weights rows.
    rows : Float64Array
        All data rows, shape ``(N, data_dimension)``.
    """

    solver: Solver[DataT, ModelT]
    residual_calculator: ResidualCalculator
    evaluator: ModelEvaluator
    rows: Float64Array

    @property
    def data_count(self) -> int:
        """
        Number of data rows.

        Returns
        -------
        int
            ``N``.
        """
        return int(self.rows.shape[0])

    def hypothesis_chunk(self, row_count: int) -> int:
        """
        Most hypotheses to evaluate at once against ``row_count`` rows.

        Parameters
        ----------
        row_count : int
            Number of rows in the block.

        Returns
        -------
        int
            Chunk size keeping each residual block at about four million entries.
        """
        return max(1, RESIDUAL_BUDGET // max(row_count, 1))

    def hypotheses(self, samples: Float64Array) -> Float64Array:
        """
        Screen and solve minimal samples, keeping the finite models.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples with shape ``(B, sample_size, data_dimension)``.

        Returns
        -------
        Float64Array
            Model parameters with a leading hypothesis axis, possibly of length zero.
        """
        is_valid = self.solver.screen_samples(samples)
        if not bool(np.any(is_valid)):
            return np.empty(0, dtype=np.float64)
        parameters = self.solver.solve_minimal(samples[is_valid])
        is_finite = np.all(np.isfinite(parameters), axis=tuple(range(1, parameters.ndim)))
        return parameters[is_finite]

    def best_of(self, parameters: Float64Array) -> Candidate | None:
        """
        Evaluate hypotheses against every row and keep the lowest-loss one.

        Parameters
        ----------
        parameters : Float64Array
            Finite model parameters with a leading hypothesis axis of length ``K``.

        Returns
        -------
        Candidate | None
            The best hypothesis, or ``None`` if ``K`` is zero.
        """
        best: Candidate | None = None
        chunk = self.hypothesis_chunk(self.data_count)
        for start in range(0, int(parameters.shape[0]), chunk):
            residuals = self.residual_calculator.calculate(
                parameters[start : start + chunk], self.rows
            )
            losses = self.evaluator.loss(residuals)
            winner = int(np.argmin(losses))
            if best is None or float(losses[winner]) < best.loss:
                # A copy, so that the result does not keep the whole block alive.
                best = Candidate(
                    parameters=parameters[start + winner].copy(),
                    residuals=residuals[winner].copy(),
                    loss=float(losses[winner]),
                )
        return best

    def candidate(self, parameters: Float64Array) -> Candidate:
        """
        Score one model against every row.

        Parameters
        ----------
        parameters : Float64Array
            Finite parameters of one model, without the hypothesis axis.

        Returns
        -------
        Candidate
            The model with its residuals and loss.
        """
        residuals = self.residual_calculator.calculate(parameters[np.newaxis], self.rows)
        return Candidate(
            parameters=parameters,
            residuals=residuals[0],
            loss=float(self.evaluator.loss(residuals)[0]),
        )

    def fit(self, indices: IndexArray, initial: Float64Array | None) -> Float64Array | None:
        """
        Fit one model to a subset of rows with equal weights.

        Parameters
        ----------
        indices : IndexArray
            Rows to fit, more than a minimal sample.
        initial : Float64Array | None
            Current best parameters to start an iterative solver from.

        Returns
        -------
        Float64Array | None
            Finite parameters, or ``None`` when the rows determine no model.
        """
        parameters = self.solver.solve_weighted(
            self.rows[indices], np.ones(indices.shape[0], dtype=np.float64), initial
        )
        if parameters is None or not bool(np.all(np.isfinite(parameters))):
            return None
        return parameters

    def refit(self, weights: Float64Array, initial: Float64Array | None) -> Candidate | None:
        """
        Fit one model to weighted rows and score it against every row.

        Only rows with positive weight reach the solver, and fewer of them than a
        minimal sample do not reach it at all.

        Parameters
        ----------
        weights : Float64Array
            Non-negative weight per row, shape ``(N,)``.
        initial : Float64Array | None
            Current best parameters to start an iterative solver from.

        Returns
        -------
        Candidate | None
            The refitted model, or ``None`` when the weighted rows determine none.
        """
        is_used = weights > 0.0
        if int(np.count_nonzero(is_used)) < self.solver.sample_size:
            return None
        parameters = self.solver.solve_weighted(self.rows[is_used], weights[is_used], initial)
        if parameters is None or not bool(np.all(np.isfinite(parameters))):
            return None
        return self.candidate(parameters)

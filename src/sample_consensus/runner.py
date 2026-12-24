from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from array_type import Float64Array

from .candidate import Candidate
from .quality import EvaluatorConfig, ModelEvaluator
from .refinement import RefinementParameters
from .rejection_history import RejectionHistory
from .residual_calculator import ResidualCalculator
from .result import ConsensusResult
from .sampling import Sampler, UniformSampler
from .solver import Solver
from .termination import TerminationCriterion

RESIDUAL_BUDGET = 1 << 22


@dataclass(frozen=True, eq=False)
class SACRunner[DataT, ModelT]:
    """
    Robust model fitting by sample consensus, assembled from interchangeable parts.

    Each field answers one question a SAC variant answers differently:

    - ``solver`` — how model parameters are computed from rows;
    - ``residual_calculator`` — how far a row lies from a model;
    - ``evaluator_config`` — how residuals rank models (RANSAC, MSAC, LMedS, MAGSAC++);
    - ``sampler`` — which rows form each minimal sample (uniform, PROSAC);
    - ``termination`` and ``refinement`` — when to stop, and how much to polish.

    ``solver`` and ``residual_calculator`` must agree on the parameter layout; every
    other combination works. MAGSAC++ with PROSAC sampling is one constructor call, for
    any model.

    Hypotheses are generated ``batch_size`` samples at a time: one batch is screened,
    solved and evaluated with stacked NumPy operations, and the termination bound is
    updated between batches. The run may therefore draw up to ``batch_size - 1`` more
    samples than the bound strictly requires, in exchange for not paying Python's call
    overhead once per sample.

    A runner is immutable and holds no per-run state, so one instance can be reused
    across calls and threads.

    Attributes
    ----------
    solver : Solver[DataT, ModelT]
        Computes model parameters from rows.
    residual_calculator : ResidualCalculator
        Measures the distance from rows to models.
    evaluator_config : EvaluatorConfig
        Rule ranking models and classifying rows.
    sampler : Sampler
        Strategy choosing minimal samples.
    termination : TerminationCriterion
        Confidence target and iteration cap.
    refinement : RefinementParameters
        Local optimisation and final re-fit budgets.
    batch_size : int
        Number of minimal samples processed together.
    seed : int | None
        Seed for the sampler's random generator. A fixed seed makes every call to
        :meth:`run` on the same data return the same result.
    """

    solver: Solver[DataT, ModelT]
    residual_calculator: ResidualCalculator
    evaluator_config: EvaluatorConfig
    sampler: Sampler = field(default_factory=UniformSampler)
    termination: TerminationCriterion = field(default_factory=TerminationCriterion)
    refinement: RefinementParameters = field(default_factory=RefinementParameters)
    batch_size: int = 64
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")

    @cached_property
    def evaluator(self) -> ModelEvaluator:
        """
        The evaluator bound to the solver and residual, built once and reused across calls.

        Returns
        -------
        ModelEvaluator
            Evaluator for this residual calculator's residuals.
        """
        return self.evaluator_config.bind(
            self.solver.sample_size, self.residual_calculator.degrees_of_freedom
        )

    def run(self, data: DataT) -> ConsensusResult[ModelT]:
        """
        Fit the model to the data, ignoring the rows no single model explains.

        Parameters
        ----------
        data : DataT
            Data in the solver's own type.

        Returns
        -------
        ConsensusResult[ModelT]
            Best model, inlier mask and residuals aligned with the input rows.

        Raises
        ------
        ValueError
            If the data is invalid or has fewer rows than a minimal sample.
        RuntimeError
            If no sample produced a model, which happens when the solver screened out
            or failed to solve every sample drawn.
        """
        rows = self.solver.to_rows(data)
        data_count = int(rows.shape[0])
        sample_size = self.solver.sample_size
        if data_count < sample_size:
            raise ValueError(f"fitting needs at least {sample_size} rows, got {data_count}")
        stream = self.sampler.start(data_count, sample_size, np.random.default_rng(self.seed))
        best: Candidate | None = None
        required = self.termination.max_iterations
        iteration = 0
        while iteration < required:
            batch = min(self.batch_size, required - iteration)
            iteration += batch
            candidate = self._best_of_batch(rows[stream.sample(batch)], rows)
            if candidate is None or (best is not None and candidate.loss >= best.loss):
                continue
            best = self._refine(candidate, rows, self.refinement.local_iterations)
            required = stream.update(
                self.evaluator.classify(best.residuals),
                self.termination,
                RejectionHistory.none(),
            )
        if best is None:
            raise RuntimeError(
                f"no model could be fitted from {iteration} samples of {data_count} rows; "
                + "every sample was degenerate"
            )
        best = self._refine(best, rows, self.refinement.final_iterations)
        return ConsensusResult(
            model=self.solver.to_model(best.parameters),
            is_inlier=self.evaluator.classify(best.residuals),
            residuals=best.residuals,
            loss=best.loss,
            iteration_count=iteration,
        )

    def _best_of_batch(self, samples: Float64Array, rows: Float64Array) -> Candidate | None:
        """
        Screen, solve and evaluate one batch of samples, keeping its best hypothesis.

        Residuals are evaluated in chunks of hypotheses so that a batch never holds
        more than about four million of them at once, whatever the number of rows.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples with shape ``(B, sample_size, data_dimension)``.
        rows : Float64Array
            All data rows, shape ``(N, data_dimension)``.

        Returns
        -------
        Candidate | None
            Lowest-loss hypothesis of the batch, or ``None`` if it produced none.
        """
        is_valid = self.solver.screen_samples(samples)
        if not bool(np.any(is_valid)):
            return None
        parameters = self.solver.solve_minimal(samples[is_valid])
        is_finite = np.all(np.isfinite(parameters), axis=tuple(range(1, parameters.ndim)))
        parameters = parameters[is_finite]
        best: Candidate | None = None
        chunk = max(1, RESIDUAL_BUDGET // int(rows.shape[0]))
        for start in range(0, int(parameters.shape[0]), chunk):
            residuals = self.residual_calculator.calculate(parameters[start : start + chunk], rows)
            losses = self.evaluator.loss(residuals)
            winner = int(np.argmin(losses))
            if best is None or float(losses[winner]) < best.loss:
                best = Candidate(
                    parameters=parameters[start + winner],
                    residuals=residuals[winner],
                    loss=float(losses[winner]),
                )
        return best

    def _refine(self, candidate: Candidate, rows: Float64Array, iterations: int) -> Candidate:
        """
        Re-fit a hypothesis to the evaluator's weights while the loss does not increase.

        Parameters
        ----------
        candidate : Candidate
            Hypothesis to start from.
        rows : Float64Array
            All data rows, shape ``(N, data_dimension)``.
        iterations : int
            Maximum number of re-fits.

        Returns
        -------
        Candidate
            The refined hypothesis, never worse than ``candidate``.
        """
        best = candidate
        for _ in range(iterations):
            parameters = self.solver.solve_weighted(rows, self.evaluator.weights(best.residuals))
            if parameters is None or not bool(np.all(np.isfinite(parameters))):
                break
            residuals = self.residual_calculator.calculate(parameters[np.newaxis], rows)[0]
            loss = float(self.evaluator.loss(residuals[np.newaxis])[0])
            if loss > best.loss:
                break
            is_improved = loss < best.loss
            best = Candidate(parameters=parameters, residuals=residuals, loss=loss)
            if not is_improved:
                break
        return best

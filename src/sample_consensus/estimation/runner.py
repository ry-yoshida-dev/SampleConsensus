"""``SACRunner``, the estimation loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from array_type import IndexArray

from ..fitting.candidate import Candidate
from ..fitting.problem import FittingProblem
from ..fitting.residual_calculator import ResidualCalculator
from ..fitting.solver import Solver
from ..stages.evaluation import EvaluatorParameters, ModelEvaluator
from ..stages.local_optimization import (
    IterativeRefitLocalOptimizer,
    LocalOptimizer,
    LoPlusLocalOptimizer,
)
from ..stages.sampling import Sampler, UniformSampler
from ..stages.termination.criterion import TerminationCriterion
from ..stages.verification import SprtVerifier, Verifier
from .result import ConsensusResult

DEFAULT_BATCH_SIZE = 64
DEFAULT_INITIAL_BATCH_SIZE = 4
DEFAULT_FINAL_ITERATIONS = 10


@dataclass(frozen=True, eq=False)
class SACRunner[DataT, ModelT]:
    """
    Robust model fitting by sample consensus, assembled from interchangeable parts.

    Each field answers one question a SAC variant answers differently:

    - ``solver`` — how model parameters are computed from rows;
    - ``residual_calculator`` — how far a row lies from a model;
    - ``evaluator`` — how residuals rank models (RANSAC, MSAC, LMedS, MAGSAC++);
    - ``sampler`` — which rows form each minimal sample (uniform, PROSAC);
    - ``verifier`` — how hypotheses are checked against the rows (exhaustive, SPRT);
    - ``local_optimizer`` and ``final_optimizer`` — how a new best model and the
      winner are polished (LO+, iterative re-fit);
    - ``termination`` — when to stop.

    ``solver`` and ``residual_calculator`` must agree on the parameter layout; every
    other combination works. MAGSAC++ with PROSAC sampling and SPRT verification is one
    constructor call, for any model.

    Hypotheses are generated a batch of samples at a time: one batch is screened,
    solved and verified with stacked NumPy operations, and the termination bound is
    updated between batches. Batches start at ``initial_batch_size`` samples and
    double up to ``batch_size``, so easy data stops after a handful of samples while
    hard data pays Python's call overhead once per many samples. The run may draw up to
    one batch more than the bound strictly requires.

    A runner is immutable and holds no per-run state, so one instance can be reused
    across calls and threads.

    Attributes
    ----------
    solver : Solver[DataT, ModelT]
        Computes model parameters from rows.
    residual_calculator : ResidualCalculator
        Measures the distance from rows to models.
    evaluator : EvaluatorParameters
        Rule ranking models and classifying rows.
    sampler : Sampler
        Strategy choosing minimal samples.
    verifier : Verifier
        Strategy checking hypotheses against the rows.
    local_optimizer : LocalOptimizer
        Polishes every new best model while sampling.
    final_optimizer : LocalOptimizer
        Polishes the winning model after sampling.
    termination : TerminationCriterion
        Confidence target and iteration cap.
    batch_size : int
        Largest number of minimal samples processed together.
    initial_batch_size : int
        Number of samples in the first batch, at most ``batch_size``.
    seed : int | None
        Seed for the random generator behind sampling, the row order of sequential
        verification and local optimisation. A fixed seed makes every call to
        :meth:`run` on the same data return the same result.
    """

    solver: Solver[DataT, ModelT]
    residual_calculator: ResidualCalculator
    evaluator: EvaluatorParameters
    sampler: Sampler = field(default_factory=UniformSampler)
    verifier: Verifier = field(default_factory=SprtVerifier)
    local_optimizer: LocalOptimizer = field(default_factory=LoPlusLocalOptimizer)
    final_optimizer: LocalOptimizer = field(
        default_factory=lambda: IterativeRefitLocalOptimizer(iterations=DEFAULT_FINAL_ITERATIONS)
    )
    termination: TerminationCriterion = field(default_factory=TerminationCriterion)
    batch_size: int = DEFAULT_BATCH_SIZE
    initial_batch_size: int = DEFAULT_INITIAL_BATCH_SIZE
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the batch sizes."""
        SACRunner.validate_batch_sizes(self.batch_size, self.initial_batch_size)

    @staticmethod
    def validate_batch_sizes(batch_size: int, initial_batch_size: int) -> None:
        """
        Check that batches can start at one size and double up to another.

        Parameters
        ----------
        batch_size : int
            Largest number of minimal samples processed together.
        initial_batch_size : int
            Number of samples in the first batch.

        Raises
        ------
        ValueError
            If ``batch_size`` is below one or ``initial_batch_size`` does not lie
            between one and ``batch_size``.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if not 1 <= initial_batch_size <= batch_size:
            raise ValueError(
                f"initial_batch_size must lie between 1 and batch_size {batch_size}, "
                + f"got {initial_batch_size}"
            )

    @cached_property
    def model_evaluator(self) -> ModelEvaluator:
        """
        The evaluator bound to the solver and residual, built once and reused across calls.

        Returns
        -------
        ModelEvaluator
            Evaluator for this residual calculator's residuals.
        """
        return self.evaluator.bind(
            self.solver.sample_size, self.residual_calculator.degrees_of_freedom
        )

    def run(self, data: DataT, ordering: IndexArray | None = None) -> ConsensusResult[ModelT]:
        """
        Fit the model to the data, ignoring the rows no single model explains.

        Use :meth:`try_run` instead when data on which every sample is degenerate is an
        expected outcome rather than an error.

        Parameters
        ----------
        data : DataT
            Data in the solver's own type.
        ordering : IndexArray | None, default None
            Permutation of the row indices from the most to the least reliable, such as
            ``np.argsort(match_distances)``, which PROSAC samples first; ``None`` when
            the rows are already in that order. Uniform sampling ignores it.

        Returns
        -------
        ConsensusResult[ModelT]
            Best model, inlier mask and residuals aligned with the input rows.

        Raises
        ------
        ValueError
            If the data is invalid, has fewer rows than a minimal sample, the solver
            lays it out in rows of the wrong width, or ``ordering`` is not a permutation
            of its rows.
        RuntimeError
            If no sample produced a model, which happens when the solver screened out
            or failed to solve every sample drawn.
        """
        result = self.try_run(data, ordering)
        if result is None:
            # Without a model the sample bound never drops, so every allowed sample was drawn.
            raise RuntimeError(
                f"no model could be fitted from {self.termination.max_iterations} samples of "
                + f"{self.solver.to_rows(data).shape[0]} rows; every sample was degenerate"
            )
        return result

    def try_run(
        self, data: DataT, ordering: IndexArray | None = None
    ) -> ConsensusResult[ModelT] | None:
        """
        Fit the model to the data, or report that no sample produced a model.

        Identical to :meth:`run`, draws included, except that data on which the solver
        screens out or fails to solve every sample drawn yields ``None`` instead of an
        error. Such data is a normal outcome for callers fitting many small or
        near-degenerate subsets, such as the image pairs of a view graph, which can then
        branch on the result without catching exceptions.

        Parameters
        ----------
        data : DataT
            Data in the solver's own type.
        ordering : IndexArray | None, default None
            Permutation of the row indices from the most to the least reliable, which
            PROSAC samples first; ``None`` when the rows are already in that order.

        Returns
        -------
        ConsensusResult[ModelT] | None
            Best model, inlier mask and residuals aligned with the input rows, or
            ``None`` when every sample was degenerate.

        Raises
        ------
        ValueError
            If the data is invalid, has fewer rows than a minimal sample, the solver
            lays it out in rows of the wrong width, or ``ordering`` is not a permutation
            of its rows.
        """
        rows = self.solver.to_rows(data)
        if rows.ndim != 2 or rows.shape[1] != self.solver.data_dimension:
            raise ValueError(
                f"the solver laid the data out as {rows.shape}, expected rows of "
                + f"{self.solver.data_dimension} columns"
            )
        data_count = int(rows.shape[0])
        sample_size = self.solver.sample_size
        if data_count < sample_size:
            raise ValueError(f"fitting needs at least {sample_size} rows, got {data_count}")
        problem = FittingProblem(self.solver, self.residual_calculator, self.model_evaluator, rows)
        generator = np.random.default_rng(self.seed)
        stream = self.sampler.start(
            self._resolved_ordering(ordering, data_count), sample_size, generator
        )
        verification = self.verifier.start(problem, generator)
        best: Candidate | None = None
        is_inlier = np.zeros(data_count, dtype=np.bool_)
        tested_inlier_count = 0
        planned_design_count = verification.design_count
        required = self.termination.max_iterations
        iteration = 0
        batch = self.initial_batch_size
        while iteration < required:
            count = min(batch, required - iteration)
            iteration += count
            batch = min(2 * batch, self.batch_size)
            parameters = problem.hypotheses(rows[stream.sample(count)])
            candidate = verification.verify(parameters, count, best)
            is_improved = candidate is not None
            if candidate is not None:
                # The verifier's guarantee concerns models drawn from minimal samples, so it
                # is designed for the candidate's inlier count, not the optimized model's.
                tested_inlier_count = int(
                    np.count_nonzero(self.model_evaluator.classify(candidate.residuals))
                )
                verification.observe_best(tested_inlier_count)
                best = self.local_optimizer.optimize(candidate, problem, generator)
                is_inlier = self.model_evaluator.classify(best.residuals)
            if best is not None and (
                is_improved or verification.design_count != planned_design_count
            ):
                planned_design_count = verification.design_count
                required = stream.update(
                    is_inlier,
                    self.termination,
                    verification.rejection_history(tested_inlier_count),
                )
        if best is None:
            return None
        best = self.final_optimizer.optimize(best, problem, generator)
        return ConsensusResult(
            model=self.solver.to_model(best.parameters),
            is_inlier=self.model_evaluator.classify(best.residuals),
            residuals=best.residuals,
            loss=best.loss,
            iteration_count=iteration,
        )

    @staticmethod
    def _resolved_ordering(ordering: IndexArray | None, data_count: int) -> IndexArray:
        """
        Ranking of the rows to sample by, checked against their count.

        Parameters
        ----------
        ordering : IndexArray | None
            Permutation of the row indices from best to worst, or ``None`` for the rows
            in their given order.
        data_count : int
            Number of rows.

        Returns
        -------
        IndexArray
            A private read-only permutation of ``range(data_count)``.

        Raises
        ------
        ValueError
            If ``ordering`` is not a permutation of ``range(data_count)``.
        """
        if ordering is None:
            resolved = np.arange(data_count, dtype=np.intp)
        else:
            resolved = np.array(ordering, dtype=np.intp, copy=True).reshape(-1)
            if resolved.shape[0] != data_count or not np.array_equal(
                np.sort(resolved), np.arange(data_count)
            ):
                raise ValueError(
                    f"ordering must be a permutation of range({data_count}), got "
                    + f"{resolved.shape[0]} entries"
                )
        resolved.setflags(write=False)
        return resolved

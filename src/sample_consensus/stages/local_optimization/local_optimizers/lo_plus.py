"""``LoPlusLocalOptimizer``, inner RANSAC and iterative least squares."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_sampling.batch import BatchIndexSampler

from ....fitting.candidate import Candidate
from ....fitting.problem import FittingProblem
from ..local_optimizer import LocalOptimizer
from ..method import LocalOptimizerMethod

DEFAULT_INNER_ITERATIONS = 10
DEFAULT_SAMPLE_SIZE_MULTIPLIER = 7
DEFAULT_THRESHOLD_MULTIPLIER = 3.0
DEFAULT_LEAST_SQUARES_ITERATIONS = 4


@dataclass(frozen=True)
class LoPlusLocalOptimizer(LocalOptimizer, method=LocalOptimizerMethod.LO_PLUS):
    """
    LO+ (Lebeda, Matas and Chum, 2012).

    An inner RANSAC on non-minimal samples, then iterative least squares with a
    shrinking threshold.

    The inner RANSAC draws ``inner_iterations`` samples of
    ``min(|I| / 2, sample_size_multiplier * m)`` rows from the inliers ``I`` of the
    model, fits each by least squares warm-started from the model, and evaluates them
    all in one stacked call. A non-minimal sample averages out the noise a minimal one
    carries, and drawing it from the inliers keeps it free of outliers with high
    probability. The best of the inner models and the original is then refined by
    iterative least squares: each step re-fits to the evaluator's weights at a threshold
    that shrinks linearly from ``threshold_multiplier`` times the evaluator's own down
    to it, so that early steps reach inliers the model still misses and later ones fit
    them tightly. Scaling the threshold is dividing the residuals by the factor: binary
    inlier weights for RANSAC and MSAC, sigma-consensus++ weights over a shrinking
    marginalisation range for MAGSAC++, and unchanged weights for LMedS, whose scale is
    estimated from the residuals themselves. Every model met along the way competes,
    so the result is never worse than the input.

    Two simplifications against the paper keep the cost bounded and batched: the
    iterative least squares refines only the best inner model rather than each, and the
    ``sample_size_multiplier`` cap applies to the inner samples only, while the least
    squares steps fit every row with positive weight.

    The paper's evaluation found LO+ the most accurate of the LO variants at a bounded
    cost, since it runs only when the best model improves, about ``log k`` times in
    ``k`` samples.

    Attributes
    ----------
    inner_iterations : int
        Non-minimal samples drawn by the inner RANSAC. Zero skips it.
    sample_size_multiplier : int
        Cap on the inner sample size, in minimal samples. The inner RANSAC is skipped
        when half the inliers do not exceed a minimal sample.
    threshold_multiplier : float
        Ratio of the first least-squares threshold to the evaluator's, at least one.
    least_squares_iterations : int
        Re-fits of the iterative least squares. Zero skips it.
    """

    inner_iterations: int = DEFAULT_INNER_ITERATIONS
    sample_size_multiplier: int = DEFAULT_SAMPLE_SIZE_MULTIPLIER
    threshold_multiplier: float = DEFAULT_THRESHOLD_MULTIPLIER
    least_squares_iterations: int = DEFAULT_LEAST_SQUARES_ITERATIONS

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.inner_iterations < 0:
            raise ValueError(f"inner_iterations must be non-negative, got {self.inner_iterations}")
        if self.sample_size_multiplier < 1:
            raise ValueError(
                f"sample_size_multiplier must be at least 1, got {self.sample_size_multiplier}"
            )
        if not (math.isfinite(self.threshold_multiplier) and self.threshold_multiplier >= 1.0):
            raise ValueError(
                "threshold_multiplier must be a finite number of at least 1, got "
                + f"{self.threshold_multiplier}"
            )
        if self.least_squares_iterations < 0:
            raise ValueError(
                "least_squares_iterations must be non-negative, got "
                + f"{self.least_squares_iterations}"
            )

    @override
    def optimize[DataT, ModelT](
        self,
        candidate: Candidate,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> Candidate:
        """
        Run the inner RANSAC, then the iterative least squares.

        Parameters
        ----------
        candidate : Candidate
            Model to start from.
        problem : FittingProblem[DataT, ModelT]
            Rows, solver, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of the inner samples.

        Returns
        -------
        Candidate
            The best model met, never worse than ``candidate``.
        """
        best = self._inner_ransac(candidate, problem, generator)
        current = best
        for scale in self._scales():
            refitted = problem.refit(
                problem.evaluator.weights(current.residuals / scale), current.parameters
            )
            if refitted is None:
                break
            current = refitted
            if current.loss < best.loss:
                best = current
        return best

    def _inner_ransac[DataT, ModelT](
        self,
        candidate: Candidate,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> Candidate:
        """
        Fit non-minimal samples of the inliers and keep the best model.

        Parameters
        ----------
        candidate : Candidate
            Model whose inliers are sampled.
        problem : FittingProblem[DataT, ModelT]
            Rows, solver, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of the samples.

        Returns
        -------
        Candidate
            The best of ``candidate`` and the inner models.
        """
        inliers = np.flatnonzero(problem.evaluator.classify(candidate.residuals))
        minimal_size = problem.solver.sample_size
        sample_size = min(inliers.shape[0] // 2, self.sample_size_multiplier * minimal_size)
        if self.inner_iterations == 0 or sample_size <= minimal_size:
            return candidate
        samples = inliers[
            BatchIndexSampler(generator).sample(
                np.full(self.inner_iterations, inliers.shape[0], dtype=np.intp), sample_size
            )
        ]
        fits = [problem.fit(sample, candidate.parameters) for sample in samples]
        models = [parameters for parameters in fits if parameters is not None]
        if not models:
            return candidate
        inner = problem.best_of(np.stack(models))
        if inner is None or inner.loss >= candidate.loss:
            return candidate
        return inner

    def _scales(self) -> list[float]:
        """
        Threshold factors of the iterative least squares, shrinking to one.

        Returns
        -------
        list[float]
            ``least_squares_iterations`` factors from ``threshold_multiplier`` to one.
        """
        if self.least_squares_iterations == 1:
            return [1.0]
        factors: list[float] = np.linspace(
            self.threshold_multiplier, 1.0, self.least_squares_iterations
        ).tolist()
        return factors

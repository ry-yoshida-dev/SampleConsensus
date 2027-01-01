from __future__ import annotations

import numpy as np
import pytest

from sample_consensus import (
    Candidate,
    EvaluatorParameters,
    FittingProblem,
    Float64Array,
    IterativeRefitLocalOptimizer,
    LmedsEvaluatorParameters,
    LocalOptimizer,
    LocalOptimizerMethod,
    LoPlusLocalOptimizer,
    MagsacEvaluatorParameters,
    MsacEvaluatorParameters,
    RansacEvaluatorParameters,
)
from tests.line.residual_calculator import LineResidualCalculator
from tests.line.scene import LineScene
from tests.line.solver import LineSolver
from tests.line.warm_start_solver import WarmStartLineSolver

CONFIGS: list[EvaluatorParameters] = [
    RansacEvaluatorParameters(threshold=1.5),
    MsacEvaluatorParameters(threshold=1.5),
    LmedsEvaluatorParameters(),
    MagsacEvaluatorParameters(threshold=1.5),
]
CONFIG_IDS = ["ransac", "msac", "lmeds", "magsac"]
OPTIMIZERS: list[LocalOptimizer] = [IterativeRefitLocalOptimizer(), LoPlusLocalOptimizer()]
OPTIMIZER_IDS = ["iterative_refit", "lo_plus"]


def _rough_candidate(
    scene: LineScene, config: EvaluatorParameters, solver: LineSolver
) -> tuple[FittingProblem[Float64Array, Float64Array], Candidate]:
    problem = FittingProblem(
        solver=solver,
        residual_calculator=LineResidualCalculator(),
        evaluator=config.bind(2, 1),
        rows=scene.points,
    )
    # A minimal model through two nearby inliers: right line, poor accuracy.
    inliers = np.flatnonzero(scene.is_inlier)
    parameters = solver.solve_minimal(scene.points[inliers[[0, 1]]][np.newaxis])[0]
    return problem, problem.candidate(parameters)


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=OPTIMIZER_IDS)
@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_local_optimization_never_makes_the_loss_worse(
    line_scene: LineScene, config: EvaluatorParameters, optimizer: LocalOptimizer
) -> None:
    problem, candidate = _rough_candidate(line_scene, config, LineSolver())
    optimized = optimizer.optimize(candidate, problem, np.random.default_rng(0))
    assert optimized.loss <= candidate.loss


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=OPTIMIZER_IDS)
def test_local_optimization_recovers_an_accurate_line(
    line_scene: LineScene, optimizer: LocalOptimizer
) -> None:
    problem, candidate = _rough_candidate(
        line_scene, MsacEvaluatorParameters(threshold=1.5), LineSolver()
    )
    optimized = optimizer.optimize(candidate, problem, np.random.default_rng(0))
    assert line_scene.error(optimized.parameters) < 0.1
    assert optimized.loss < candidate.loss


def test_lo_plus_warm_starts_every_fit(line_scene: LineScene) -> None:
    solver = WarmStartLineSolver()
    problem, candidate = _rough_candidate(
        line_scene, MsacEvaluatorParameters(threshold=1.5), solver
    )
    _ = LoPlusLocalOptimizer(inner_iterations=6).optimize(
        candidate, problem, np.random.default_rng(1)
    )
    assert len(solver.initials) == 6 + 4
    assert all(initial is not None for initial in solver.initials)
    np.testing.assert_array_equal(solver.initials[0], candidate.parameters)


def test_lo_plus_skips_its_inner_ransac_when_inliers_are_too_few() -> None:
    scene = LineScene.generate(count=60, outlier_ratio=0.0, noise=0.5, seed=3)
    solver = WarmStartLineSolver()
    problem, candidate = _rough_candidate(scene, MsacEvaluatorParameters(threshold=1.5), solver)
    optimizer = LoPlusLocalOptimizer(inner_iterations=10, least_squares_iterations=0)
    small = FittingProblem(
        solver=solver,
        residual_calculator=problem.residual_calculator,
        evaluator=problem.evaluator,
        rows=scene.points[:5],
    )
    unchanged = optimizer.optimize(
        small.candidate(candidate.parameters), small, np.random.default_rng(0)
    )
    assert not solver.initials
    np.testing.assert_array_equal(unchanged.parameters, candidate.parameters)


def test_zero_iterations_return_the_model_unchanged(line_scene: LineScene) -> None:
    problem, candidate = _rough_candidate(
        line_scene, MsacEvaluatorParameters(threshold=1.5), LineSolver()
    )
    for optimizer in (
        IterativeRefitLocalOptimizer(iterations=0),
        LoPlusLocalOptimizer(inner_iterations=0, least_squares_iterations=0),
    ):
        assert optimizer.optimize(candidate, problem, np.random.default_rng(0)) is candidate


def test_local_optimizer_validation() -> None:
    with pytest.raises(ValueError, match="iterations"):
        _ = IterativeRefitLocalOptimizer(iterations=-1)
    with pytest.raises(ValueError, match="inner_iterations"):
        _ = LoPlusLocalOptimizer(inner_iterations=-1)
    with pytest.raises(ValueError, match="sample_size_multiplier"):
        _ = LoPlusLocalOptimizer(sample_size_multiplier=0)
    with pytest.raises(ValueError, match="threshold_multiplier"):
        _ = LoPlusLocalOptimizer(threshold_multiplier=0.5)
    with pytest.raises(ValueError, match="least_squares_iterations"):
        _ = LoPlusLocalOptimizer(least_squares_iterations=-2)


def test_build_default_builds_the_local_optimizer_of_each_method() -> None:
    assert LocalOptimizer.build_default(LocalOptimizerMethod.LO_PLUS) == LoPlusLocalOptimizer()
    assert (
        LocalOptimizer.build_default(LocalOptimizerMethod.ITERATIVE_REFIT)
        == IterativeRefitLocalOptimizer()
    )


def test_a_single_least_squares_step_weighs_by_the_unscaled_residuals(
    line_scene: LineScene,
) -> None:
    problem, candidate = _rough_candidate(
        line_scene, MsacEvaluatorParameters(threshold=1.5), LineSolver()
    )
    optimizer = LoPlusLocalOptimizer(inner_iterations=0, least_squares_iterations=1)
    optimized = optimizer.optimize(candidate, problem, np.random.default_rng(0))
    is_near = candidate.residuals <= 1.5
    expected = LineSolver().solve_weighted(
        line_scene.points[is_near], np.ones(np.count_nonzero(is_near))
    )
    assert expected is not None
    np.testing.assert_allclose(
        LineSolver().to_model(optimized.parameters), LineSolver().to_model(expected)
    )

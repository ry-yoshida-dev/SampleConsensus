from __future__ import annotations

import numpy as np
import pytest

import sample_consensus.runner as runner_module
from sample_consensus import (
    EvaluatorConfig,
    Float64Array,
    LmedsEvaluatorConfig,
    MagsacEvaluatorConfig,
    MsacEvaluatorConfig,
    ProsacSampler,
    RansacEvaluatorConfig,
    RefinementParameters,
    SACRunner,
    TerminationCriterion,
)
from tests.line_residual_calculator import LineResidualCalculator
from tests.line_scene import LineScene
from tests.line_solver import LineSolver
from tests.solutionless_line_solver import SolutionlessLineSolver

CONFIGS: list[EvaluatorConfig] = [
    RansacEvaluatorConfig(threshold=1.5),
    MsacEvaluatorConfig(threshold=1.5),
    LmedsEvaluatorConfig(),
    MagsacEvaluatorConfig(threshold=1.5),
]
CONFIG_IDS = ["ransac", "msac", "lmeds", "magsac"]


@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_every_evaluator_recovers_the_model(line_scene: LineScene, config: EvaluatorConfig) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=config,
        seed=0,
    ).run(line_scene.points)
    assert line_scene.error(result.model) < 0.1
    assert line_scene.recall(result.is_inlier) > 0.97
    assert line_scene.precision(result.is_inlier) > 0.97


@pytest.mark.parametrize("config", [CONFIGS[1], CONFIGS[3]], ids=["msac", "magsac"])
def test_heavy_clutter_is_handled(cluttered_line_scene: LineScene, config: EvaluatorConfig) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=config,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert cluttered_line_scene.error(result.model) < 0.2
    assert cluttered_line_scene.recall(result.is_inlier) > 0.95


def test_a_fixed_seed_makes_runs_reproducible(line_scene: LineScene) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        seed=42,
    )
    first = runner.run(line_scene.points)
    second = runner.run(line_scene.points)
    np.testing.assert_array_equal(first.model, second.model)
    np.testing.assert_array_equal(first.is_inlier, second.is_inlier)
    assert first.iteration_count == second.iteration_count


def test_clean_data_stops_after_the_first_batch(line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        batch_size=16,
        seed=0,
    ).run(line_scene.points[line_scene.is_inlier])
    assert result.iteration_count == 16
    assert result.inlier_ratio > 0.99


def test_iterations_never_exceed_the_cap(cluttered_line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        termination=TerminationCriterion(max_iterations=50),
        batch_size=16,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert result.iteration_count == 50


def test_prosac_needs_far_fewer_samples_with_an_informative_ranking(
    cluttered_line_scene: LineScene,
) -> None:
    is_outlier = np.logical_not(cluttered_line_scene.is_inlier)
    quality: Float64Array = is_outlier.astype(np.float64) + np.random.default_rng(0).random(
        is_outlier.size
    )
    ordering = np.argsort(quality).astype(np.intp)
    uniform = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        batch_size=8,
        seed=0,
    ).run(cluttered_line_scene.points)
    progressive = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        sampler=ProsacSampler(ordering=ordering),
        batch_size=8,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert progressive.iteration_count * 4 < uniform.iteration_count
    assert cluttered_line_scene.recall(progressive.is_inlier) > 0.95


def test_prosac_with_an_uninformative_ranking_still_succeeds(line_scene: LineScene) -> None:
    ordering = np.random.default_rng(1).permutation(line_scene.points.shape[0]).astype(np.intp)
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MagsacEvaluatorConfig(threshold=1.5),
        sampler=ProsacSampler(ordering=ordering),
        seed=0,
    ).run(line_scene.points)
    assert line_scene.recall(result.is_inlier) > 0.97
    assert line_scene.precision(result.is_inlier) > 0.97


@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_refinement_never_makes_the_loss_worse(
    line_scene: LineScene, config: EvaluatorConfig
) -> None:
    unrefined = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=config,
        refinement=RefinementParameters(local_iterations=0, final_iterations=0),
        seed=3,
    ).run(line_scene.points)
    refined = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=config,
        refinement=RefinementParameters(local_iterations=0, final_iterations=10),
        seed=3,
    ).run(line_scene.points)
    assert refined.loss <= unrefined.loss


def test_chunked_residual_evaluation_gives_the_same_result(
    line_scene: LineScene, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MagsacEvaluatorConfig(threshold=1.5),
        seed=5,
    )
    whole = runner.run(line_scene.points)
    monkeypatch.setattr(runner_module, "RESIDUAL_BUDGET", 3 * line_scene.points.shape[0])
    chunked = runner.run(line_scene.points)
    np.testing.assert_allclose(chunked.model, whole.model)
    np.testing.assert_array_equal(chunked.is_inlier, whole.is_inlier)


def test_result_is_aligned_with_the_input(line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.5),
        seed=0,
    ).run(line_scene.points)
    count = line_scene.points.shape[0]
    assert result.is_inlier.shape == (count,)
    assert result.residuals.shape == (count,)
    np.testing.assert_array_equal(result.is_inlier, result.residuals <= 1.5)
    np.testing.assert_array_equal(result.inlier_indices, np.flatnonzero(result.is_inlier))
    assert result.inlier_count == int(np.count_nonzero(result.is_inlier))
    assert "inliers=" in str(result)


def test_too_few_rows_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="at least 2 rows"):
        _ = SACRunner(
            solver=LineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator_config=MsacEvaluatorConfig(threshold=1.0),
        ).run(np.zeros((1, 2)))


def test_all_degenerate_samples_is_a_runtime_error() -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.0),
        termination=TerminationCriterion(max_iterations=200),
    )
    with pytest.raises(RuntimeError, match="no model"):
        _ = runner.run(np.ones((50, 2)))


def test_samples_without_solutions_is_a_runtime_error(line_scene: LineScene) -> None:
    runner = SACRunner(
        solver=SolutionlessLineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=1.0),
        termination=TerminationCriterion(max_iterations=200),
    )
    with pytest.raises(RuntimeError, match="no model"):
        _ = runner.run(line_scene.points)


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        _ = SACRunner(
            solver=LineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator_config=MsacEvaluatorConfig(threshold=1.0),
            batch_size=0,
        )
    with pytest.raises(ValueError, match="confidence"):
        _ = TerminationCriterion(confidence=1.0)
    with pytest.raises(ValueError, match="max_iterations"):
        _ = TerminationCriterion(max_iterations=0)
    with pytest.raises(ValueError, match="local_iterations"):
        _ = RefinementParameters(local_iterations=-1)


def test_required_iterations_follow_the_standard_bound() -> None:
    criterion = TerminationCriterion(confidence=0.99, max_iterations=100_000)
    assert criterion.required_iterations(500, 1000, 4) == 72
    assert criterion.required_iterations(500, 1000, 7) == 588
    assert criterion.required_iterations(1000, 1000, 4) == 1
    assert criterion.required_iterations(3, 1000, 4) == 100_000
    assert TerminationCriterion(max_iterations=50).required_iterations(500, 1000, 7) == 50

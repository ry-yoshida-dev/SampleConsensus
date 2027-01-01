from __future__ import annotations

import numpy as np
import pytest

import sample_consensus.fitting.problem as fitting_problem_module
from sample_consensus import (
    ConsensusResult,
    EvaluatorParameters,
    ExhaustiveVerifier,
    Float64Array,
    IndexArray,
    IterativeRefitLocalOptimizer,
    LmedsEvaluatorParameters,
    LocalOptimizer,
    LoPlusLocalOptimizer,
    MagsacEvaluatorParameters,
    MsacEvaluatorParameters,
    ProsacSampler,
    ProsacTermination,
    RansacEvaluatorParameters,
    SACRunner,
    SprtVerifier,
    TerminationCriterion,
    Verifier,
)
from sample_consensus.stages.sampling import UniformStream
from tests.line.misdeclared_solver import MisdeclaredLineSolver
from tests.line.residual_calculator import LineResidualCalculator
from tests.line.scene import LineScene
from tests.line.solutionless_solver import SolutionlessLineSolver
from tests.line.solver import LineSolver
from tests.line.unfittable_solver import UnfittableLineSolver
from tests.line.warm_start_solver import WarmStartLineSolver

CONFIGS: list[EvaluatorParameters] = [
    RansacEvaluatorParameters(threshold=1.5),
    MsacEvaluatorParameters(threshold=1.5),
    LmedsEvaluatorParameters(),
    MagsacEvaluatorParameters(threshold=1.5),
]
CONFIG_IDS = ["ransac", "msac", "lmeds", "magsac"]
VERIFIERS: list[Verifier] = [ExhaustiveVerifier(), SprtVerifier()]
VERIFIER_IDS = ["exhaustive", "sprt"]


@pytest.mark.parametrize("verifier", VERIFIERS, ids=VERIFIER_IDS)
@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_every_evaluator_recovers_the_model(
    line_scene: LineScene, config: EvaluatorParameters, verifier: Verifier
) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=config,
        verifier=verifier,
        seed=0,
    ).run(line_scene.points)
    assert line_scene.error(result.model) < 0.1
    assert line_scene.recall(result.is_inlier) > 0.97
    assert line_scene.precision(result.is_inlier) > 0.97


@pytest.mark.parametrize("verifier", VERIFIERS, ids=VERIFIER_IDS)
@pytest.mark.parametrize("config", [CONFIGS[1], CONFIGS[3]], ids=["msac", "magsac"])
def test_heavy_clutter_is_handled(
    cluttered_line_scene: LineScene, config: EvaluatorParameters, verifier: Verifier
) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=config,
        verifier=verifier,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert cluttered_line_scene.error(result.model) < 0.2
    assert cluttered_line_scene.recall(result.is_inlier) > 0.95


def test_sequential_verification_matches_exhaustive_on_large_data() -> None:
    scene = LineScene.generate(count=20_000, outlier_ratio=0.9, noise=0.5, seed=23)
    results = [
        SACRunner(
            solver=LineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator=MsacEvaluatorParameters(threshold=1.5),
            verifier=verifier,
            seed=1,
        ).run(scene.points)
        for verifier in VERIFIERS
    ]
    for result in results:
        assert scene.error(result.model) < 0.05
        assert scene.recall(result.is_inlier) > 0.97
    exhaustive, sequential = results
    assert sequential.iteration_count < 1.5 * exhaustive.iteration_count


def test_a_fixed_seed_makes_runs_reproducible(line_scene: LineScene) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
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
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        initial_batch_size=4,
        seed=0,
    ).run(line_scene.points[line_scene.is_inlier])
    assert result.iteration_count == 4
    assert result.inlier_ratio > 0.99


def test_batches_grow_geometrically_up_to_the_batch_size(
    cluttered_line_scene: LineScene, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts: list[int] = []
    original = UniformStream.sample

    def recording_sample(stream: UniformStream, count: int) -> IndexArray:
        counts.append(count)
        return original(stream, count)

    monkeypatch.setattr(UniformStream, "sample", recording_sample)
    _ = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        termination=TerminationCriterion(max_iterations=100),
        batch_size=16,
        initial_batch_size=4,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert counts == [4, 8, 16, 16, 16, 16, 16, 8]


def test_iterations_never_exceed_the_cap(cluttered_line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        termination=TerminationCriterion(max_iterations=50),
        batch_size=16,
        seed=0,
    ).run(cluttered_line_scene.points)
    assert result.iteration_count == 50


def _informative_ordering(scene: LineScene) -> IndexArray:
    is_outlier = np.logical_not(scene.is_inlier)
    quality: Float64Array = is_outlier.astype(np.float64) + np.random.default_rng(0).random(
        is_outlier.size
    )
    return np.argsort(quality).astype(np.intp)


@pytest.mark.parametrize("verifier", VERIFIERS, ids=VERIFIER_IDS)
def test_non_random_pool_termination_needs_far_fewer_samples_with_an_informative_ranking(
    cluttered_line_scene: LineScene, verifier: Verifier
) -> None:
    uniform = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        verifier=verifier,
        batch_size=8,
        seed=0,
    ).run(cluttered_line_scene.points)
    progressive = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        sampler=ProsacSampler(termination=ProsacTermination.NON_RANDOM_POOL),
        verifier=verifier,
        batch_size=8,
        seed=0,
    ).run(cluttered_line_scene.points, _informative_ordering(cluttered_line_scene))
    assert progressive.iteration_count * 4 < uniform.iteration_count
    assert cluttered_line_scene.recall(progressive.is_inlier) > 0.95


def test_prosac_with_a_noisy_ranking_ends_long_before_the_cap() -> None:
    scene = LineScene.generate(count=1000, outlier_ratio=0.8, noise=0.5, seed=29)
    generator = np.random.default_rng(3)
    quality = np.where(scene.is_inlier, generator.random(1000), generator.random(1000) + 0.6)
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        sampler=ProsacSampler(),
        termination=TerminationCriterion(confidence=0.99, max_iterations=10_000),
        seed=0,
    ).run(scene.points, np.argsort(quality).astype(np.intp))
    assert result.iteration_count < 200
    assert scene.recall(result.is_inlier) > 0.95


def test_prosac_with_an_uninformative_ranking_still_succeeds(line_scene: LineScene) -> None:
    ordering = np.random.default_rng(1).permutation(line_scene.points.shape[0]).astype(np.intp)
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MagsacEvaluatorParameters(threshold=1.5),
        sampler=ProsacSampler(),
        seed=0,
    ).run(line_scene.points, ordering)
    assert line_scene.recall(result.is_inlier) > 0.97
    assert line_scene.precision(result.is_inlier) > 0.97


@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_final_refinement_never_makes_the_loss_worse(
    line_scene: LineScene, config: EvaluatorParameters
) -> None:
    unrefined = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=config,
        local_optimizer=IterativeRefitLocalOptimizer(iterations=0),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=0),
        seed=3,
    ).run(line_scene.points)
    refined = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=config,
        local_optimizer=IterativeRefitLocalOptimizer(iterations=0),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=10),
        seed=3,
    ).run(line_scene.points)
    assert refined.loss <= unrefined.loss


def test_local_optimization_and_refinement_warm_start_the_solver(line_scene: LineScene) -> None:
    solver = WarmStartLineSolver()
    _ = SACRunner(
        solver=solver,
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        local_optimizer=LoPlusLocalOptimizer(),
        seed=0,
    ).run(line_scene.points)
    assert solver.initials
    assert all(initial is not None for initial in solver.initials)


def test_chunked_residual_evaluation_gives_the_same_result(
    line_scene: LineScene, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MagsacEvaluatorParameters(threshold=1.5),
        verifier=ExhaustiveVerifier(),
        seed=5,
    )
    whole = runner.run(line_scene.points)
    monkeypatch.setattr(fitting_problem_module, "RESIDUAL_BUDGET", 3 * line_scene.points.shape[0])
    chunked = runner.run(line_scene.points)
    np.testing.assert_allclose(chunked.model, whole.model)
    np.testing.assert_array_equal(chunked.is_inlier, whole.is_inlier)


def test_result_is_aligned_with_the_input(line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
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
            evaluator=MsacEvaluatorParameters(threshold=1.0),
        ).run(np.zeros((1, 2)))


def test_rows_of_the_wrong_width_are_a_value_error(line_scene: LineScene) -> None:
    with pytest.raises(ValueError, match="3 columns"):
        _ = SACRunner(
            solver=MisdeclaredLineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator=MsacEvaluatorParameters(threshold=1.0),
        ).run(line_scene.points)


def test_all_degenerate_samples_is_a_runtime_error() -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.0),
        termination=TerminationCriterion(max_iterations=200),
    )
    with pytest.raises(RuntimeError, match="no model"):
        _ = runner.run(np.ones((50, 2)))


def test_samples_without_solutions_is_a_runtime_error(line_scene: LineScene) -> None:
    runner = SACRunner(
        solver=SolutionlessLineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.0),
        termination=TerminationCriterion(max_iterations=200),
    )
    with pytest.raises(RuntimeError, match="no model"):
        _ = runner.run(line_scene.points)


def test_try_run_reports_all_degenerate_samples_as_none(line_scene: LineScene) -> None:
    termination = TerminationCriterion(max_iterations=200)
    degenerate = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.0),
        termination=termination,
    )
    solutionless = SACRunner(
        solver=SolutionlessLineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.0),
        termination=termination,
    )
    assert degenerate.try_run(np.ones((50, 2))) is None
    assert solutionless.try_run(line_scene.points) is None
    with pytest.raises(RuntimeError, match="from 200 samples of 50 rows"):
        _ = degenerate.run(np.ones((50, 2)))


@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_try_run_matches_run_when_a_model_is_found(
    line_scene: LineScene, config: EvaluatorParameters
) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=config,
        seed=3,
    )
    expected = runner.run(line_scene.points)
    result = runner.try_run(line_scene.points)
    assert result is not None
    np.testing.assert_array_equal(result.model, expected.model)
    np.testing.assert_array_equal(result.is_inlier, expected.is_inlier)
    np.testing.assert_array_equal(result.residuals, expected.residuals)
    assert result.loss == expected.loss
    assert result.iteration_count == expected.iteration_count


def test_try_run_still_rejects_invalid_data() -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.0),
    )
    with pytest.raises(ValueError, match="at least 2 rows"):
        _ = runner.try_run(np.ones((1, 2)))


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        _ = SACRunner(
            solver=LineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator=MsacEvaluatorParameters(threshold=1.0),
            batch_size=0,
        )
    with pytest.raises(ValueError, match="initial_batch_size"):
        _ = SACRunner(
            solver=LineSolver(),
            residual_calculator=LineResidualCalculator(),
            evaluator=MsacEvaluatorParameters(threshold=1.0),
            batch_size=8,
            initial_batch_size=16,
        )
    with pytest.raises(ValueError, match="confidence"):
        _ = TerminationCriterion(confidence=1.0)
    with pytest.raises(ValueError, match="max_iterations"):
        _ = TerminationCriterion(max_iterations=0)


def test_run_rejects_an_ordering_that_is_not_a_permutation(line_scene: LineScene) -> None:
    runner = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        sampler=ProsacSampler(),
        seed=0,
    )
    count = line_scene.points.shape[0]
    duplicated = np.zeros(count, dtype=np.intp)
    with pytest.raises(ValueError, match="permutation"):
        _ = runner.run(line_scene.points, duplicated)
    with pytest.raises(ValueError, match="permutation"):
        _ = runner.run(line_scene.points, np.arange(count + 1, dtype=np.intp))


def test_a_single_sample_in_batches_of_one_is_allowed(line_scene: LineScene) -> None:
    result = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        termination=TerminationCriterion(max_iterations=1),
        batch_size=1,
        initial_batch_size=1,
        seed=0,
    ).run(line_scene.points)
    assert result.iteration_count == 1


@pytest.mark.parametrize("failure", [None, np.full(3, np.nan)], ids=["none", "nan"])
@pytest.mark.parametrize(
    "optimizer",
    [IterativeRefitLocalOptimizer(), LoPlusLocalOptimizer()],
    ids=["iterative_refit", "lo_plus"],
)
def test_the_best_sampled_model_survives_when_every_refit_fails(
    line_scene: LineScene, optimizer: LocalOptimizer, failure: Float64Array | None
) -> None:
    result = SACRunner(
        solver=UnfittableLineSolver(failure=failure),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        local_optimizer=optimizer,
        final_optimizer=optimizer,
        seed=0,
    ).run(line_scene.points)
    unrefined = SACRunner(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=1.5),
        local_optimizer=IterativeRefitLocalOptimizer(iterations=0),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=0),
        seed=0,
    ).run(line_scene.points)
    assert np.all(np.isfinite(result.model))
    assert line_scene.recall(result.is_inlier) > 0.8
    if isinstance(optimizer, IterativeRefitLocalOptimizer):
        np.testing.assert_array_equal(result.model, unrefined.model)


def test_a_result_needs_one_residual_per_inlier_flag() -> None:
    with pytest.raises(ValueError, match="must align"):
        _ = ConsensusResult(
            model=None,
            is_inlier=np.ones(3, dtype=np.bool_),
            residuals=np.zeros(2),
            loss=0.0,
            iteration_count=1,
        )

from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import (
    ExhaustiveVerifier,
    FittingProblem,
    Float64Array,
    LmedsEvaluatorParameters,
    MagsacEvaluatorParameters,
    MsacEvaluatorParameters,
    SprtVerifier,
    Verifier,
    VerifierMethod,
)
from sample_consensus.stages.verification import (
    ExhaustiveVerificationRun,
    SprtDesign,
    SprtVerificationRun,
)
from tests.line.counting_residual_calculator import CountingLineResidualCalculator
from tests.line.residual_calculator import LineResidualCalculator
from tests.line.scene import LineScene
from tests.line.solver import LineSolver


def _problem(
    scene: LineScene, threshold: float = 1.5
) -> FittingProblem[Float64Array, Float64Array]:
    return FittingProblem(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=threshold).bind(2, 1),
        rows=scene.points,
    )


def _hypotheses(scene: LineScene, count: int, seed: int) -> Float64Array:
    indices = np.random.default_rng(seed).integers(0, scene.points.shape[0], (count, 2))
    problem = _problem(scene)
    return problem.hypotheses(scene.points[indices])


def test_optimal_design_is_the_fixed_point_of_its_recursion() -> None:
    design = SprtDesign.optimal(0.2, 0.01, model_cost=200.0, models_per_sample=1.5)
    divergence = 0.99 * math.log(0.99 / 0.8) + 0.01 * math.log(0.01 / 0.2)
    offset = 200.0 * divergence / 1.5 + 1.0
    assert design.decision_threshold == pytest.approx(
        offset + math.log(design.decision_threshold), rel=1e-12
    )
    assert design.is_active
    assert design.minimum_rejection_length == math.ceil(
        math.log(design.decision_threshold) / math.log(0.99 / 0.8)
    )
    assert not SprtDesign.inactive(0.0, 1.0).is_active


def test_rejection_probability_solves_walds_equation() -> None:
    design = SprtDesign.optimal(0.3, 0.02, model_cost=100.0, models_per_sample=1.0)
    for ratio in (0.25, 0.3, 0.6):
        probability = float(SprtDesign.rejection_probabilities([design], ratio)[0])
        exponent = -math.log(probability) / math.log(design.decision_threshold)
        value = ratio * (0.02 / 0.3) ** exponent + (1.0 - ratio) * (0.98 / 0.7) ** exponent
        assert value == pytest.approx(1.0, abs=1e-10)
        assert 0.0 < probability < 1.0
    at_design = float(SprtDesign.rejection_probabilities([design], 0.3)[0])
    assert at_design == pytest.approx(1.0 / design.decision_threshold, rel=1e-9)


def test_rejection_probability_of_inactive_and_hopeless_designs() -> None:
    design = SprtDesign.optimal(0.3, 0.02, model_cost=100.0, models_per_sample=1.0)
    probabilities = SprtDesign.rejection_probabilities(
        [SprtDesign.inactive(0.0, 1.0), design], 0.03
    )
    np.testing.assert_array_equal(probabilities, [0.0, 1.0])


def test_design_validation() -> None:
    with pytest.raises(ValueError, match="delta < epsilon"):
        _ = SprtDesign.optimal(0.1, 0.2, model_cost=100.0, models_per_sample=1.0)
    with pytest.raises(ValueError, match="model_cost"):
        _ = SprtVerifier(model_cost=0.0)


def test_exhaustive_run_keeps_only_a_better_hypothesis(line_scene: LineScene) -> None:
    problem = _problem(line_scene)
    run = ExhaustiveVerifier().start(problem, np.random.default_rng(0))
    parameters = _hypotheses(line_scene, 32, seed=1)
    best = run.verify(parameters, 32, None)
    assert best is not None
    expected = problem.best_of(parameters)
    assert expected is not None
    assert best.loss == expected.loss
    assert run.verify(parameters, 32, best) is None
    assert run.design_count == 0
    assert run.rejection_history(100).sample_counts.shape == (0,)
    assert run.verify(np.empty(0), 0, best) is None


def test_sequential_run_finds_what_exhaustive_finds_with_far_fewer_rows() -> None:
    scene = LineScene.generate(count=20_000, outlier_ratio=0.85, noise=0.5, seed=31)
    calculator = CountingLineResidualCalculator()
    problem = FittingProblem(
        solver=LineSolver(),
        residual_calculator=calculator,
        evaluator=MsacEvaluatorParameters(threshold=1.5).bind(2, 1),
        rows=scene.points,
    )
    run = SprtVerifier().start(problem, np.random.default_rng(0))
    assert isinstance(run, SprtVerificationRun)
    exhaustive = ExhaustiveVerifier().start(_problem(scene), np.random.default_rng(0))
    best = None
    exhaustive_best = None
    for batch in range(40):
        parameters = _hypotheses(scene, 64, seed=batch)
        candidate = run.verify(parameters, 64, best)
        if candidate is not None:
            best = candidate
            run.observe_best(int(np.count_nonzero(problem.evaluator.classify(best.residuals))))
        reference = exhaustive.verify(parameters, 64, exhaustive_best)
        if reference is not None:
            exhaustive_best = reference
    assert best is not None
    assert exhaustive_best is not None
    assert best.loss <= 1.05 * exhaustive_best.loss
    assert run.design_count > 1
    assert run.designs[-1].is_active
    # Most models were dismissed after a few dozen rows each, not 20000.
    assert sum(calculator.counts) < 0.1 * 40 * 64 * scene.points.shape[0]
    history = run.rejection_history(
        int(np.count_nonzero(problem.evaluator.classify(best.residuals)))
    )
    assert int(np.sum(history.sample_counts)) == 40 * 64
    assert 0.0 < history.current_rejection_probability < 0.2


def test_sequential_run_never_returns_a_worse_model(line_scene: LineScene) -> None:
    problem = FittingProblem(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=MagsacEvaluatorParameters(threshold=1.5).bind(2, 1),
        rows=line_scene.points,
    )
    run = SprtVerifier().start(problem, np.random.default_rng(2))
    best = None
    for batch in range(20):
        candidate = run.verify(_hypotheses(line_scene, 16, seed=batch), 16, best)
        if candidate is not None:
            assert best is None or candidate.loss < best.loss
            best = candidate
            run.observe_best(int(np.count_nonzero(problem.evaluator.classify(best.residuals))))
    assert best is not None


def test_sequential_verifier_falls_back_to_exhaustive_for_lmeds(line_scene: LineScene) -> None:
    problem = FittingProblem(
        solver=LineSolver(),
        residual_calculator=LineResidualCalculator(),
        evaluator=LmedsEvaluatorParameters().bind(2, 1),
        rows=line_scene.points,
    )
    run = SprtVerifier().start(problem, np.random.default_rng(0))
    assert isinstance(run, ExhaustiveVerificationRun)


@pytest.mark.parametrize("gap", [1e-9, 1e-10, 1e-12])
def test_no_test_is_designed_for_ratios_too_close_to_tell_apart(gap: float) -> None:
    design = SprtDesign.optimal(0.5, 0.5 - gap, model_cost=200.0, models_per_sample=1.0)
    assert not design.is_active


def test_the_best_candidate_does_not_keep_its_block_alive(line_scene: LineScene) -> None:
    candidate = _problem(line_scene).best_of(_hypotheses(line_scene, 16, seed=0))
    assert candidate is not None
    assert candidate.residuals.base is None
    assert candidate.parameters.base is None


def test_sequential_run_waits_for_a_model_and_pools_its_delta_estimates(
    line_scene: LineScene,
) -> None:
    run = SprtVerifier().start(_problem(line_scene), np.random.default_rng(0))
    assert isinstance(run, SprtVerificationRun)
    for batch in range(3):
        _ = run.verify(_hypotheses(line_scene, 16, seed=batch), 16, None)
    # Without a best model, epsilon is zero and no design could be active.
    assert run.design_count == 1
    assert run.false_tested_count == 3 * line_scene.points.shape[0]
    run.observe_best(line_scene.points.shape[0] // 2)
    assert run.design_count == 2
    assert run.designs[-1].is_active


def test_build_default_builds_the_verifier_of_each_method() -> None:
    assert Verifier.build_default(VerifierMethod.SPRT) == SprtVerifier()
    assert Verifier.build_default(VerifierMethod.EXHAUSTIVE) == ExhaustiveVerifier()

from __future__ import annotations

import numpy as np
import pytest

from sample_consensus import (
    EvaluatorMethod,
    EvaluatorParameters,
    LmedsEvaluator,
    LmedsEvaluatorParameters,
    MagsacEvaluator,
    MagsacEvaluatorParameters,
    MagsacKernel,
    MsacEvaluatorParameters,
    RansacEvaluatorParameters,
    UniformGridFunction,
)

RESIDUALS = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, np.inf], [0.5, 0.5, 0.5, 9.0, 9.0, 9.0]])


def test_ransac_loss_counts_outliers() -> None:
    evaluator = RansacEvaluatorParameters(threshold=3.0).bind(4, 4)
    np.testing.assert_array_equal(evaluator.loss(RESIDUALS), [2.0, 3.0])
    np.testing.assert_array_equal(evaluator.classify(RESIDUALS[0]), [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(evaluator.weights(RESIDUALS[0]), [1, 1, 1, 1, 0, 0])


def test_msac_loss_is_an_effective_outlier_count() -> None:
    evaluator = MsacEvaluatorParameters(threshold=2.0).bind(4, 4)
    expected = [0.0 + 0.25 + 1.0 + 1.0 + 1.0 + 1.0, 3 * 0.0625 + 3.0]
    np.testing.assert_allclose(evaluator.loss(RESIDUALS), expected)


def test_msac_breaks_ties_ransac_cannot() -> None:
    tight = np.array([[0.1, 0.1, 0.1, 10.0]])
    loose = np.array([[2.0, 2.0, 2.0, 10.0]])
    ransac = RansacEvaluatorParameters(threshold=3.0).bind(2, 2)
    msac = MsacEvaluatorParameters(threshold=3.0).bind(2, 2)
    assert ransac.loss(tight)[0] == ransac.loss(loose)[0]
    assert msac.loss(tight)[0] < msac.loss(loose)[0]


def test_lmeds_scale_recovers_gaussian_noise() -> None:
    generator = np.random.default_rng(0)
    noise = np.abs(generator.normal(0.0, 2.0, 20_000))
    residuals = np.concatenate([noise, generator.uniform(50.0, 100.0, 8_000)])
    evaluator = LmedsEvaluator(sample_size=4)
    assert evaluator.scale(noise) == pytest.approx(2.0, rel=0.02)
    is_inlier = evaluator.classify(residuals)
    assert float(np.mean(is_inlier[:20_000])) > 0.95
    assert not bool(np.any(is_inlier[20_000:]))


@pytest.mark.parametrize("degrees", [1, 2, 3, 4])
def test_lmeds_scale_and_inliers_follow_the_degrees_of_freedom(degrees: int) -> None:
    errors = np.random.default_rng(1).normal(0.0, 2.0, (50_000, degrees))
    residuals = np.linalg.norm(errors, axis=1)
    evaluator = LmedsEvaluatorParameters().bind(4, degrees)
    assert isinstance(evaluator, LmedsEvaluator)
    assert evaluator.scale(residuals) == pytest.approx(2.0, rel=0.02)
    # The two-sided probability of 2.5 standard deviations of a Gaussian.
    assert float(np.mean(evaluator.classify(residuals))) == pytest.approx(0.9876, abs=0.003)


def test_lmeds_keeps_the_constants_of_rousseeuw_for_one_degree_of_freedom() -> None:
    evaluator = LmedsEvaluator(sample_size=2)
    assert evaluator.median_scale == pytest.approx(1.4826, rel=1e-5)
    assert evaluator.inlier_multiple == pytest.approx(2.5, rel=1e-12)


def test_lmeds_accepts_no_row_of_a_model_that_cannot_explain_half_of_them() -> None:
    evaluator = LmedsEvaluator(sample_size=2)
    residuals = np.array([0.0, 0.0, 0.1, np.inf, np.inf, np.inf, np.inf])
    assert not bool(np.any(evaluator.classify(residuals)))
    np.testing.assert_array_equal(evaluator.weights(residuals), 0.0)
    np.testing.assert_array_equal(
        evaluator.classify(np.array([0.0, 0.1, 0.1, 0.1, np.inf])), [1, 1, 1, 1, 0]
    )


def test_magsac_loss_rises_from_zero_to_one() -> None:
    evaluator = MagsacEvaluatorParameters(threshold=2.0).bind(4, 4)
    residuals = np.linspace(0.0, 8.0, 801)
    per_row = evaluator.loss(residuals[:, np.newaxis])
    assert per_row[0] == 0.0
    assert bool(np.all(np.diff(per_row) >= 0.0))
    np.testing.assert_allclose(per_row[residuals >= 6.0], 1.0)
    assert evaluator.loss(np.array([[np.inf]]))[0] == 1.0


def test_magsac_weights_fall_from_one_to_zero() -> None:
    evaluator = MagsacEvaluatorParameters(threshold=2.0).bind(4, 4)
    residuals = np.linspace(0.0, 8.0, 801)
    weights = evaluator.weights(residuals)
    assert weights[0] == pytest.approx(1.0)
    assert bool(np.all(np.diff(weights) <= 0.0))
    np.testing.assert_array_equal(weights[residuals >= 6.0], 0.0)
    assert evaluator.weights(np.array([np.inf]))[0] == 0.0


@pytest.mark.parametrize("degrees", [1, 2, 3, 4])
def test_magsac_loss_is_the_m_estimator_of_its_weights(degrees: int) -> None:
    evaluator = MagsacEvaluator(threshold=3.0, maximum_threshold=9.0, degrees_of_freedom=degrees)
    residuals = np.array([0.5, 1.5, 3.0, 5.0, 7.5])
    step = 1e-5
    slope = (evaluator.exact_loss(residuals + step) - evaluator.exact_loss(residuals - step)) / (
        2 * step
    )
    ratio = slope / (residuals * evaluator.exact_weights(residuals))
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)


@pytest.mark.parametrize("degrees", [1, 2, 4, 6])
def test_magsac_tables_match_the_exact_functions(degrees: int) -> None:
    evaluator = MagsacEvaluator(threshold=1.0, maximum_threshold=3.0, degrees_of_freedom=degrees)
    residuals = np.linspace(0.0, 4.0, 40_001)
    np.testing.assert_allclose(
        evaluator.loss(residuals[:, np.newaxis]), evaluator.exact_loss(residuals), atol=1e-6
    )
    np.testing.assert_allclose(
        evaluator.weights(residuals), evaluator.exact_weights(residuals), atol=1e-6
    )


@pytest.mark.parametrize("maximum_threshold", [0.004, 3.0, 250.0])
@pytest.mark.parametrize("degrees", [1, 2, 3, 4, 6])
def test_magsac_rescaled_tables_match_tables_built_at_the_threshold(
    degrees: int, maximum_threshold: float
) -> None:
    # Tabulating the exact functions over the evaluator's own residual range is what
    # binding did before the kernel was shared; rescaling must reproduce it.
    evaluator = MagsacEvaluator(
        threshold=maximum_threshold / 3.0,
        maximum_threshold=maximum_threshold,
        degrees_of_freedom=degrees,
    )
    node_count = evaluator.loss_function.values.shape[0]
    direct_loss = UniformGridFunction.tabulate(evaluator.exact_loss, maximum_threshold, node_count)
    direct_weights = UniformGridFunction.tabulate(
        evaluator.exact_weights, maximum_threshold, node_count
    )
    residuals = np.linspace(0.0, 1.2 * maximum_threshold, 30_001)
    np.testing.assert_allclose(
        evaluator.loss(residuals[:, np.newaxis]), direct_loss(residuals), rtol=0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        evaluator.weight_function(residuals), direct_weights(residuals), rtol=0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        evaluator.weights(residuals), evaluator.exact_weights(residuals), rtol=0.0, atol=1e-6
    )


@pytest.mark.parametrize("degrees", [1, 2, 4])
def test_magsac_loss_and_weights_depend_on_the_residual_relative_to_the_maximum(
    degrees: int,
) -> None:
    unit = MagsacEvaluator(threshold=0.5, maximum_threshold=1.0, degrees_of_freedom=degrees)
    wide = MagsacEvaluator(threshold=40.0, maximum_threshold=120.0, degrees_of_freedom=degrees)
    generator = np.random.default_rng(0)
    normalized = np.concatenate(
        [[0.0, 1e-9, unit.weight_floor, 1.0, np.inf], generator.uniform(0.0, 1.3, 5000)]
    )
    normalized = np.concatenate([normalized, generator.uniform(0.0, 0.04, 2000)])
    np.testing.assert_allclose(
        wide.loss(120.0 * normalized[:, np.newaxis]),
        unit.loss(normalized[:, np.newaxis]),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        wide.weights(120.0 * normalized), unit.weights(normalized), rtol=1e-12, atol=1e-14
    )
    assert wide.weight_floor == pytest.approx(120.0 * unit.weight_floor, rel=1e-15)
    assert wide.maximum_sigma == pytest.approx(120.0 * unit.maximum_sigma, rel=1e-15)


def test_magsac_kernel_is_tabulated_once_per_degree_of_freedom_and_shared() -> None:
    narrow = MagsacEvaluatorParameters(threshold=0.7).bind(4, 2)
    wide = MagsacEvaluatorParameters(threshold=9.0, marginalization_factor=5.0).bind(7, 2)
    assert isinstance(narrow, MagsacEvaluator)
    assert isinstance(wide, MagsacEvaluator)
    assert narrow.kernel is wide.kernel is MagsacKernel.from_degrees_of_freedom(2)
    assert MagsacKernel.from_degrees_of_freedom(3) is not MagsacKernel.from_degrees_of_freedom(2)
    assert narrow.loss_function.values is wide.loss_function.values
    assert not narrow.kernel.loss_function.values.flags.writeable
    assert not narrow.kernel.weight_function.values.flags.writeable
    assert narrow.loss_function.end == pytest.approx(2.1)
    assert wide.loss_function.end == pytest.approx(45.0)
    with pytest.raises(ValueError, match="degree of freedom"):
        _ = MagsacKernel.from_degrees_of_freedom(0)


def test_magsac_kernel_near_table_exists_only_for_one_degree_of_freedom() -> None:
    kernel = MagsacKernel.from_degrees_of_freedom(1)
    assert kernel.near_weight_function is not None
    assert kernel.log_weight_slope > 0.0
    assert kernel.weight_floor > 0.0
    assert MagsacKernel.from_degrees_of_freedom(2).near_weight_function is None
    assert MagsacKernel.from_degrees_of_freedom(2).log_weight_slope == 0.0
    np.testing.assert_allclose(kernel.exact_loss(np.array([0.0, 1.0, 2.0])), [0.0, 1.0, 1.0])
    np.testing.assert_allclose(kernel.exact_weights(np.array([0.0, 1.0])), [1.0, 0.0])


def test_magsac_with_one_degree_of_freedom_clips_its_weight_at_the_floor() -> None:
    evaluator = MagsacEvaluator(threshold=1.0, maximum_threshold=3.0, degrees_of_freedom=1)
    assert evaluator.weight_floor > 0.0
    weights = evaluator.exact_weights(np.array([0.0, 0.5 * evaluator.weight_floor, 0.5, 2.9]))
    np.testing.assert_allclose(weights[:2], 1.0)
    assert 0.0 < weights[3] < weights[2] < 1.0
    assert evaluator.exact_loss(np.array([0.0]))[0] == 0.0
    assert MagsacEvaluator(1.0, 3.0, 2).weight_floor == 0.0


def test_magsac_loss_of_mostly_outlying_rows_is_summed_sparsely() -> None:
    evaluator = MagsacEvaluator(threshold=1.0, maximum_threshold=3.0, degrees_of_freedom=2)
    generator = np.random.default_rng(0)
    residuals = generator.uniform(0.0, 300.0, (8, 5000))
    residuals[3] = np.inf
    residuals[5, :40] = generator.uniform(0.0, 3.0, 40)
    expected = np.sum(evaluator.loss_function(residuals), axis=-1)
    np.testing.assert_allclose(evaluator.loss(residuals), expected, rtol=1e-12)
    dense = generator.uniform(0.0, 3.0, (4, 100))
    np.testing.assert_allclose(
        evaluator.loss(dense), np.sum(evaluator.exact_loss(dense), axis=-1), atol=1e-4
    )


@pytest.mark.parametrize("count", [7, 8])
def test_lmeds_loss_is_the_median_squared_residual(count: int) -> None:
    residuals = np.abs(np.random.default_rng(count).normal(size=(5, count)))
    residuals[2, 3] = np.inf
    evaluator = LmedsEvaluator(sample_size=2)
    np.testing.assert_allclose(
        evaluator.loss(residuals), np.median(residuals * residuals, axis=1), rtol=1e-15
    )


def test_magsac_classifies_by_threshold_but_weighs_up_to_the_maximum() -> None:
    config = MagsacEvaluatorParameters(threshold=2.0, marginalization_factor=3.0)
    evaluator = config.bind(4, 4)
    residuals = np.array([1.9, 2.1, 5.9, 6.1])
    np.testing.assert_array_equal(evaluator.classify(residuals), [True, False, False, False])
    assert bool(np.all(evaluator.weights(residuals)[:3] > 0.0))
    assert evaluator.weights(residuals)[3] == 0.0
    assert config.maximum_threshold == 6.0


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan"), float("inf")])
def test_thresholds_are_validated(threshold: float) -> None:
    for config_type in (
        RansacEvaluatorParameters,
        MsacEvaluatorParameters,
        MagsacEvaluatorParameters,
    ):
        with pytest.raises(ValueError, match="threshold"):
            _ = config_type(threshold=threshold)


def test_magsac_validation() -> None:
    with pytest.raises(ValueError, match="marginalization_factor"):
        _ = MagsacEvaluatorParameters(threshold=1.0, marginalization_factor=0.5)
    with pytest.raises(ValueError, match="degree of freedom"):
        _ = MagsacEvaluatorParameters(threshold=1.0).bind(2, 0)
    with pytest.raises(ValueError, match="below threshold"):
        _ = MagsacEvaluator(threshold=2.0, maximum_threshold=1.0, degrees_of_freedom=4)


@pytest.mark.parametrize(
    ("evaluator", "config_type"),
    [
        (EvaluatorMethod.MAGSAC_PLUS_PLUS, MagsacEvaluatorParameters),
        (EvaluatorMethod.MSAC, MsacEvaluatorParameters),
        (EvaluatorMethod.RANSAC, RansacEvaluatorParameters),
        (EvaluatorMethod.LMEDS, LmedsEvaluatorParameters),
    ],
)
def test_build_default_builds_the_parameters_of_each_method(
    evaluator: EvaluatorMethod, config_type: type[EvaluatorParameters]
) -> None:
    config = EvaluatorParameters.build_default(evaluator, 2.5)
    assert type(config) is config_type
    assert config.method is evaluator
    assert evaluator.is_threshold_used is (evaluator is not EvaluatorMethod.LMEDS)
    if evaluator.is_threshold_used:
        with pytest.raises(ValueError, match="threshold"):
            _ = EvaluatorParameters.build_default(evaluator, -1.0)

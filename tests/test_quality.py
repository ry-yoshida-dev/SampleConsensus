from __future__ import annotations

import numpy as np
import pytest

from sample_consensus import (
    LmedsEvaluator,
    MagsacEvaluator,
    MagsacEvaluatorConfig,
    MsacEvaluatorConfig,
    RansacEvaluatorConfig,
)

RESIDUALS = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, np.inf], [0.5, 0.5, 0.5, 9.0, 9.0, 9.0]])


def test_ransac_loss_counts_outliers() -> None:
    evaluator = RansacEvaluatorConfig(threshold=3.0).bind(4, 4)
    np.testing.assert_array_equal(evaluator.loss(RESIDUALS), [2.0, 3.0])
    np.testing.assert_array_equal(evaluator.classify(RESIDUALS[0]), [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(evaluator.weights(RESIDUALS[0]), [1, 1, 1, 1, 0, 0])


def test_msac_loss_is_an_effective_outlier_count() -> None:
    evaluator = MsacEvaluatorConfig(threshold=2.0).bind(4, 4)
    expected = [0.0 + 0.25 + 1.0 + 1.0 + 1.0 + 1.0, 3 * 0.0625 + 3.0]
    np.testing.assert_allclose(evaluator.loss(RESIDUALS), expected)


def test_msac_breaks_ties_ransac_cannot() -> None:
    tight = np.array([[0.1, 0.1, 0.1, 10.0]])
    loose = np.array([[2.0, 2.0, 2.0, 10.0]])
    ransac = RansacEvaluatorConfig(threshold=3.0).bind(2, 2)
    msac = MsacEvaluatorConfig(threshold=3.0).bind(2, 2)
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


def test_magsac_loss_rises_from_zero_to_one() -> None:
    evaluator = MagsacEvaluatorConfig(threshold=2.0).bind(4, 4)
    residuals = np.linspace(0.0, 8.0, 801)
    per_row = evaluator.loss(residuals[:, np.newaxis])
    assert per_row[0] == 0.0
    assert bool(np.all(np.diff(per_row) >= 0.0))
    np.testing.assert_allclose(per_row[residuals >= 6.0], 1.0)
    assert evaluator.loss(np.array([[np.inf]]))[0] == 1.0


def test_magsac_weights_fall_from_one_to_zero() -> None:
    evaluator = MagsacEvaluatorConfig(threshold=2.0).bind(4, 4)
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
    # One degree of freedom has a logarithmic weight near zero, which linear
    # interpolation follows to about 1e-4 over the first few percent of the range.
    is_smooth = residuals >= (0.1 if degrees == 1 else 0.0)
    np.testing.assert_allclose(
        evaluator.weights(residuals)[is_smooth],
        evaluator.exact_weights(residuals)[is_smooth],
        atol=1e-6,
    )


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
    config = MagsacEvaluatorConfig(threshold=2.0, marginalization_factor=3.0)
    evaluator = config.bind(4, 4)
    residuals = np.array([1.9, 2.1, 5.9, 6.1])
    np.testing.assert_array_equal(evaluator.classify(residuals), [True, False, False, False])
    assert bool(np.all(evaluator.weights(residuals)[:3] > 0.0))
    assert evaluator.weights(residuals)[3] == 0.0
    assert config.maximum_threshold == 6.0


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan"), float("inf")])
def test_thresholds_are_validated(threshold: float) -> None:
    for config_type in (RansacEvaluatorConfig, MsacEvaluatorConfig, MagsacEvaluatorConfig):
        with pytest.raises(ValueError, match="threshold"):
            _ = config_type(threshold=threshold)


def test_magsac_validation() -> None:
    with pytest.raises(ValueError, match="marginalization_factor"):
        _ = MagsacEvaluatorConfig(threshold=1.0, marginalization_factor=0.5)
    with pytest.raises(ValueError, match="degree of freedom"):
        _ = MagsacEvaluatorConfig(threshold=1.0).bind(2, 0)
    with pytest.raises(ValueError, match="below threshold"):
        _ = MagsacEvaluator(threshold=2.0, maximum_threshold=1.0, degrees_of_freedom=4)

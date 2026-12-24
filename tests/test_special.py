from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import ChiDistribution, IncompleteGamma, UniformGridFunction

ARGUMENTS = np.array([0.0, 1e-10, 1e-3, 0.1, 0.5, 1.0, 1.49, 1.51, 2.5, 7.0, 30.0, 300.0])


def test_upper_gamma_of_order_one_half_matches_erfc() -> None:
    expected = np.array([math.sqrt(math.pi) * math.erfc(math.sqrt(x)) for x in ARGUMENTS])
    np.testing.assert_allclose(IncompleteGamma.upper(0.5, ARGUMENTS), expected, rtol=1e-13)


def test_upper_gamma_of_order_one_is_the_exponential_tail() -> None:
    np.testing.assert_allclose(
        IncompleteGamma.upper(1.0, ARGUMENTS), np.exp(-ARGUMENTS), rtol=1e-13
    )


@pytest.mark.parametrize("order", [0.5, 1.0, 1.5, 2.0, 4.5])
def test_upper_gamma_satisfies_the_recurrence(order: float) -> None:
    left = IncompleteGamma.upper(order + 1.0, ARGUMENTS)
    right = order * IncompleteGamma.upper(order, ARGUMENTS) + ARGUMENTS**order * np.exp(-ARGUMENTS)
    np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("order", [0.5, 1.5, 3.0, 12.5])
def test_lower_and_upper_sum_to_the_complete_gamma(order: float) -> None:
    total = IncompleteGamma.lower(order, ARGUMENTS) + IncompleteGamma.upper(order, ARGUMENTS)
    np.testing.assert_allclose(total, math.gamma(order), rtol=1e-13)


def test_limits_at_zero_and_infinity() -> None:
    limits = np.array([0.0, np.inf])
    np.testing.assert_allclose(IncompleteGamma.lower(1.5, limits), [0.0, math.gamma(1.5)])
    np.testing.assert_allclose(IncompleteGamma.upper(1.5, limits), [math.gamma(1.5), 0.0])
    np.testing.assert_allclose(IncompleteGamma.regularized_lower(1.5, limits), [0.0, 1.0])


def test_shape_is_preserved() -> None:
    values = np.linspace(0.0, 5.0, 12).reshape(3, 4)
    assert IncompleteGamma.upper(2.5, values).shape == (3, 4)


@pytest.mark.parametrize("order", [-1.0, float("nan"), float("inf")])
def test_invalid_order_is_rejected(order: float) -> None:
    with pytest.raises(ValueError, match="order"):
        _ = IncompleteGamma.upper(order, ARGUMENTS)
    with pytest.raises(ValueError, match="order"):
        _ = IncompleteGamma.lower(order, ARGUMENTS)


def test_order_zero_is_valid_for_the_upper_function_only() -> None:
    with pytest.raises(ValueError, match="positive"):
        _ = IncompleteGamma.lower(0.0, ARGUMENTS)


def test_upper_gamma_of_order_zero_is_the_exponential_integral() -> None:
    # Reference values of E1 from Abramowitz and Stegun, table 5.1, to 16 digits.
    arguments = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 10.0, np.inf])
    expected = [
        np.inf,
        1.8229239584193906,
        0.5597735947761608,
        0.21938393439552062,
        0.04890051070806112,
        4.156968929685324e-06,
        0.0,
    ]
    np.testing.assert_allclose(IncompleteGamma.upper(0.0, arguments), expected, rtol=1e-13)


def test_exponential_integral_is_smooth_across_its_two_regions() -> None:
    step = 1e-5
    values = IncompleteGamma.upper(0.0, np.array([1.0 - step, 1.0 + step]))
    slope = (values[1] - values[0]) / (2.0 * step)
    assert slope == pytest.approx(-math.exp(-1.0), rel=1e-8)


def test_grid_function_interpolates_linearly_and_stays_flat_beyond_its_end() -> None:
    function = UniformGridFunction.tabulate(lambda x: 2.0 * x + 1.0, end=4.0, node_count=5)
    arguments = np.array([[0.0, 0.25, 1.5, 4.0], [4.5, np.inf, 3.999, 2.0]])
    expected = np.array([[1.0, 1.5, 4.0, 9.0], [9.0, 9.0, 8.998, 5.0]])
    np.testing.assert_allclose(function(arguments), expected, rtol=1e-12)
    np.testing.assert_allclose(function.row_sums(arguments), expected.sum(axis=1), rtol=1e-12)


def test_grid_function_row_sums_agree_on_sparse_and_dense_blocks() -> None:
    function = UniformGridFunction.tabulate(np.sqrt, end=2.0, node_count=257)
    generator = np.random.default_rng(1)
    sparse = generator.uniform(2.0, 50.0, (6, 400))
    sparse[1, :10] = generator.uniform(0.0, 2.0, 10)
    sparse[4, -3:] = generator.uniform(0.0, 2.0, 3)
    dense = generator.uniform(0.0, 3.0, (6, 400))
    for block in (sparse, dense):
        np.testing.assert_allclose(
            function.row_sums(block), np.sum(function(block), axis=-1), rtol=1e-12
        )


def test_rescaled_grid_function_stretches_the_argument_and_shares_its_table() -> None:
    function = UniformGridFunction.tabulate(np.sqrt, end=1.0, node_count=65)
    rescaled = function.rescaled(250.0)
    arguments = np.array([0.0, 1.3, 77.7, 249.9, 250.0, 400.0, np.inf])
    np.testing.assert_allclose(rescaled(arguments), function(arguments / 250.0), rtol=1e-14)
    assert rescaled.end == 250.0
    assert function.end == 1.0
    assert rescaled.values is function.values
    assert rescaled.slopes is function.slopes
    blocks = np.array([[0.5, 300.0, 12.0], [np.inf, 250.0, 0.0]])
    np.testing.assert_allclose(rescaled.row_sums(blocks), function.row_sums(blocks / 250.0))
    with pytest.raises(ValueError, match="end"):
        _ = function.rescaled(0.0)
    with pytest.raises(ValueError, match="end"):
        _ = function.rescaled(math.inf)


def test_grid_function_validation() -> None:
    with pytest.raises(ValueError, match="node_count"):
        _ = UniformGridFunction.tabulate(np.sqrt, end=1.0, node_count=1)
    with pytest.raises(ValueError, match="end"):
        _ = UniformGridFunction(values=np.zeros(3), end=0.0)
    with pytest.raises(ValueError, match="finite"):
        _ = UniformGridFunction(values=np.array([0.0, np.nan]), end=1.0)


def test_negative_or_nan_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _ = IncompleteGamma.lower(1.0, np.array([1.0, -0.5]))
    with pytest.raises(ValueError, match="non-negative"):
        _ = IncompleteGamma.upper(1.0, np.array([np.nan]))


def test_chi_quantile_with_two_degrees_has_a_closed_form() -> None:
    for probability in (0.5, 0.9, 0.99):
        expected = math.sqrt(-2.0 * math.log1p(-probability))
        assert ChiDistribution(2).quantile(probability) == pytest.approx(expected, rel=1e-12)


def test_chi_quantile_with_one_degree_is_the_folded_normal() -> None:
    assert ChiDistribution(1).quantile(0.95) == pytest.approx(1.959963984540054, rel=1e-12)


@pytest.mark.parametrize("degrees", [1, 2, 3, 4, 9])
def test_chi_cdf_inverts_the_quantile(degrees: int) -> None:
    distribution = ChiDistribution(degrees)
    for probability in (0.01, 0.5, 0.99):
        assert distribution.cdf(distribution.quantile(probability)) == pytest.approx(probability)


def test_magsac_reference_constant_is_reproduced() -> None:
    assert ChiDistribution(4).quantile(0.99) == pytest.approx(3.6437, abs=1e-4)
    reference_quantile = 3.64
    tail = IncompleteGamma.upper(1.5, np.array([0.5 * reference_quantile**2]))[0]
    assert tail == pytest.approx(0.0036572608340910764, rel=1e-12)


def test_chi_distribution_validation() -> None:
    with pytest.raises(ValueError, match="degrees_of_freedom"):
        _ = ChiDistribution(0)
    with pytest.raises(ValueError, match="probability"):
        _ = ChiDistribution(2).quantile(1.0)
    with pytest.raises(ValueError, match="non-negative"):
        _ = ChiDistribution(2).cdf(-1.0)

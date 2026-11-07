from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import ChiDistribution, IncompleteGamma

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


@pytest.mark.parametrize("order", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_order_is_rejected(order: float) -> None:
    with pytest.raises(ValueError, match="order"):
        _ = IncompleteGamma.upper(order, ARGUMENTS)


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

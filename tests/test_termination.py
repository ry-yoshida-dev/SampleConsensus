from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import RejectionHistory, TerminationCriterion


def test_all_inlier_probability_draws_without_replacement() -> None:
    probability = TerminationCriterion.all_inlier_probability(
        np.array([500.0, 3.0, 1000.0]), np.array([1000.0]), 4
    )
    expected = (500 * 499 * 498 * 497) / (1000 * 999 * 998 * 997)
    np.testing.assert_allclose(probability, [expected, 0.0, 1.0])


def test_remaining_iterations_follow_the_standard_bound() -> None:
    criterion = TerminationCriterion(confidence=0.99, max_iterations=100_000)
    probabilities = TerminationCriterion.all_inlier_probability(
        np.array([500.0, 1000.0, 3.0]), np.array([1000.0]), 4
    )
    remaining = criterion.remaining_iterations(probabilities, np.zeros(3), RejectionHistory.none())
    standard = math.log(0.01) / math.log1p(-probabilities[0])
    assert remaining[0] == pytest.approx(standard, rel=1e-12)
    assert remaining[1] == 0.0
    assert remaining[2] == math.inf
    drawn = criterion.remaining_iterations(
        probabilities[:1], np.array([30.0]), RejectionHistory.none()
    )
    assert drawn[0] == pytest.approx(standard - 30.0, rel=1e-12)


def test_remaining_iterations_match_the_sequential_test_bound_of_the_paper() -> None:
    criterion = TerminationCriterion(confidence=0.99, max_iterations=1_000_000)
    probability = 0.01
    history = RejectionHistory(
        sample_counts=np.array([100, 50, 7], dtype=np.intp),
        rejection_probabilities=np.array([0.0, 0.3, 0.1]),
    )
    remaining = float(
        criterion.remaining_iterations(np.array([probability]), np.array([157.0]), history)[0]
    )
    earlier = 100 * math.log1p(-probability) + 50 * math.log1p(-probability * 0.7)
    total = 150 + (math.log(0.01) - earlier) / math.log1p(-probability * 0.9)
    assert 157.0 + remaining == pytest.approx(total, rel=1e-12)
    exact = float(
        criterion.remaining_iterations(
            np.array([probability]), np.array([157.0]), RejectionHistory.none()
        )[0]
    )
    assert remaining > exact


def test_samples_of_a_smaller_pool_go_to_the_least_reliable_designs_first() -> None:
    criterion = TerminationCriterion(confidence=0.99)
    history = RejectionHistory(
        sample_counts=np.array([40, 60], dtype=np.intp),
        rejection_probabilities=np.array([0.5, 0.1]),
    )
    probability = 0.05
    remaining = float(
        criterion.remaining_iterations(np.array([probability]), np.array([30.0]), history)[0]
    )
    log_miss = 30 * math.log1p(-probability * 0.5)
    expected = (math.log(0.01) - log_miss) / math.log1p(-probability * 0.9)
    assert remaining == pytest.approx(expected, rel=1e-12)


def test_a_design_that_rejects_every_good_model_never_terminates() -> None:
    history = RejectionHistory(
        sample_counts=np.array([10], dtype=np.intp), rejection_probabilities=np.array([1.0])
    )
    remaining = TerminationCriterion().remaining_iterations(
        np.array([0.5]), np.array([10.0]), history
    )
    assert remaining[0] == math.inf


def test_coarsened_history_merges_the_designs_no_longer_in_use() -> None:
    history = RejectionHistory(
        sample_counts=np.array([5, 9, 4], dtype=np.intp),
        rejection_probabilities=np.array([0.4, 0.2, 0.1]),
    )
    coarse = history.coarsened()
    np.testing.assert_array_equal(coarse.sample_counts, [14, 4])
    np.testing.assert_allclose(coarse.rejection_probabilities, [0.4, 0.1])
    assert history.earlier_sample_count == 14
    assert history.current_rejection_probability == pytest.approx(0.1)
    assert RejectionHistory.none().coarsened().current_rejection_probability == 0.0


def test_rejection_history_validation() -> None:
    with pytest.raises(ValueError, match="align"):
        _ = RejectionHistory(np.zeros(2, dtype=np.intp), np.zeros(3))
    with pytest.raises(ValueError, match="non-negative"):
        _ = RejectionHistory(np.array([-1], dtype=np.intp), np.zeros(1))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _ = RejectionHistory(np.zeros(1, dtype=np.intp), np.array([1.5]))

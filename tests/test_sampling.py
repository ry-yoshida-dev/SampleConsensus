from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import ProsacSampler, TerminationCriterion, UniformSampler
from sample_consensus.sampling import BinomialTail, ProsacStream


def test_uniform_sampler_is_reproducible_and_covers_every_row() -> None:
    first = UniformSampler().start(50, 4, np.random.default_rng(3)).sample(500)
    second = UniformSampler().start(50, 4, np.random.default_rng(3)).sample(500)
    np.testing.assert_array_equal(first, second)
    assert np.unique(first).shape[0] == 50


def test_samplers_reject_a_population_smaller_than_the_sample() -> None:
    generator = np.random.default_rng(0)
    with pytest.raises(ValueError, match="cannot draw"):
        _ = UniformSampler().start(3, 4, generator)
    with pytest.raises(ValueError, match="cannot draw"):
        _ = ProsacSampler().start(3, 4, generator)


def test_prosac_starts_with_the_best_rows_and_always_includes_the_newest() -> None:
    stream = ProsacSampler().start(200, 4, np.random.default_rng(4))
    assert isinstance(stream, ProsacStream)
    samples = stream.sample(300)
    np.testing.assert_array_equal(samples[0], np.arange(4))
    newest = samples.max(axis=1)
    assert bool(np.all(np.diff(newest) >= 0))
    assert int(newest[-1]) < 200


def test_prosac_maps_positions_through_the_ordering() -> None:
    ordering = np.random.default_rng(5).permutation(100).astype(np.intp)
    samples = ProsacSampler(ordering=ordering).start(100, 3, np.random.default_rng(6)).sample(50)
    np.testing.assert_array_equal(np.sort(samples[0]), np.sort(ordering[:3]))
    rank = np.empty(100, dtype=np.intp)
    rank[ordering] = np.arange(100)
    assert int(rank[samples].max()) < 60


def test_prosac_falls_back_to_uniform_sampling_after_its_horizon() -> None:
    stream = ProsacSampler(growth_horizon=50).start(30, 2, np.random.default_rng(7))
    assert isinstance(stream, ProsacStream)
    _ = stream.sample(int(stream.stage_boundaries[-1]))
    late = stream.sample(4000)
    assert np.unique(late).shape[0] == 30
    assert bool(np.all(np.diff(late, axis=1) != 0))


def test_prosac_rejects_an_ordering_that_is_not_a_permutation() -> None:
    generator = np.random.default_rng(0)
    with pytest.raises(ValueError, match="permutation"):
        _ = ProsacSampler(ordering=np.array([0, 1, 1, 2], dtype=np.intp)).start(4, 2, generator)
    with pytest.raises(ValueError, match="permutation"):
        _ = ProsacSampler(ordering=np.arange(5, dtype=np.intp)).start(4, 2, generator)
    with pytest.raises(ValueError, match="growth_horizon"):
        _ = ProsacSampler(growth_horizon=0)


def test_binomial_critical_counts_match_the_definition() -> None:
    trials = np.arange(0, 40, dtype=np.intp)
    critical = BinomialTail.critical_counts(trials, 0.05, 0.05)
    for count, threshold in zip(trials, critical, strict=True):
        mass = [
            math.comb(int(count), i) * 0.05**i * 0.95 ** (int(count) - i)
            for i in range(int(count) + 1)
        ]
        tail = [sum(mass[j:]) for j in range(int(count) + 2)]
        assert tail[int(threshold)] < 0.05
        assert threshold == 0 or tail[int(threshold) - 1] >= 0.05


def test_binomial_normal_approximation_is_within_one_count() -> None:
    trials = np.arange(513, 1500, dtype=np.intp)
    approximate = BinomialTail.critical_counts(trials, 0.05, 0.05)
    # The exact table is private, but it is the reference the approximation must match.
    exact = BinomialTail._exact_table(1499, 0.05, 0.05)[513:]  # pyright: ignore[reportPrivateUsage]
    assert float(np.max(np.abs(approximate - exact))) <= 1.0


def test_prosac_termination_rewards_a_ranking_that_puts_inliers_first() -> None:
    population = 500
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:250] = True
    stream = ProsacSampler().start(population, 7, np.random.default_rng(8))
    uniform = UniformSampler().start(population, 7, np.random.default_rng(8))
    criterion = TerminationCriterion()
    assert stream.required_iterations(is_inlier, criterion) <= 2
    assert uniform.required_iterations(is_inlier, criterion) > 500
    shuffled = np.random.default_rng(9).permutation(is_inlier)
    uniform_bound = uniform.required_iterations(shuffled, criterion)
    assert uniform_bound // 2 < stream.required_iterations(shuffled, criterion) <= uniform_bound


def test_prosac_termination_ignores_support_that_could_be_chance() -> None:
    population = 500
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:8] = True
    stream = ProsacSampler().start(population, 7, np.random.default_rng(10))
    criterion = TerminationCriterion(max_iterations=5000)
    assert stream.required_iterations(is_inlier, criterion) == 5000


def test_prosac_probabilities_are_validated() -> None:
    with pytest.raises(ValueError, match="chance_consistency"):
        _ = ProsacSampler(chance_consistency=0.0)
    with pytest.raises(ValueError, match="significance"):
        _ = ProsacSampler(significance=0.7)

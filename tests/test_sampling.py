from __future__ import annotations

import math

import numpy as np
import pytest

from sample_consensus import (
    BinomialTail,
    ConsensusSampling,
    ProsacSampler,
    ProsacTermination,
    RejectionHistory,
    TerminationCriterion,
    UniformSampler,
)
from sample_consensus.stages.sampling import ProsacSchedule, ProsacStream

NON_RANDOM_POOL = ProsacSampler(termination=ProsacTermination.NON_RANDOM_POOL)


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
    _ = stream.sample(int(stream.schedule.stage_boundaries[-1]))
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


def test_full_set_termination_is_the_bound_of_uniform_sampling() -> None:
    population = 500
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:250] = True
    stream = ProsacSampler().start(population, 7, np.random.default_rng(8))
    uniform = UniformSampler().start(population, 7, np.random.default_rng(8))
    criterion = TerminationCriterion()
    history = RejectionHistory.none()
    _ = stream.sample(40)
    _ = uniform.sample(40)
    assert stream.update(is_inlier, criterion, history) == uniform.update(
        is_inlier, criterion, history
    )
    assert isinstance(stream, ProsacStream)
    assert stream.fixed_pool_size is None


def test_full_set_termination_is_not_ended_by_support_among_the_top_rows() -> None:
    # A model that only the top-ranked rows support, such as one fitted to a
    # near-degenerate part of the data, ends the run of Chum and Matas' criterion
    # within a few samples, but not RANSAC's bound over every row.
    population = 200
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:40] = True
    criterion = TerminationCriterion(confidence=0.9999, max_iterations=100_000)
    history = RejectionHistory.none()
    pool = NON_RANDOM_POOL.start(population, 5, np.random.default_rng(1))
    full = ProsacSampler().start(population, 5, np.random.default_rng(1))
    _ = pool.sample(10)
    _ = full.sample(10)
    assert pool.update(is_inlier, criterion, history) <= 20
    assert full.update(is_inlier, criterion, history) > 1000


def test_full_set_termination_keeps_the_pool_growing() -> None:
    stream = ProsacSampler().start(300, 4, np.random.default_rng(2))
    assert isinstance(stream, ProsacStream)
    is_inlier = np.zeros(300, dtype=np.bool_)
    is_inlier[:150] = True
    _ = stream.sample(20)
    _ = stream.update(is_inlier, TerminationCriterion(), RejectionHistory.none())
    assert stream.fixed_pool_size is None
    # Early in the schedule the progressive pool still holds only the top rows.
    assert int(stream.sample(5).max()) < 30


def test_non_random_pool_termination_rewards_a_ranking_that_puts_inliers_first() -> None:
    population = 500
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:250] = True
    stream = NON_RANDOM_POOL.start(population, 7, np.random.default_rng(8))
    uniform = UniformSampler().start(population, 7, np.random.default_rng(8))
    criterion = TerminationCriterion()
    history = RejectionHistory.none()
    assert stream.update(is_inlier, criterion, history) <= 2
    assert uniform.update(is_inlier, criterion, history) > 500
    shuffled = np.random.default_rng(9).permutation(is_inlier)
    assert (
        1
        < stream.update(shuffled, criterion, history)
        <= uniform.update(shuffled, criterion, history)
    )


def test_non_random_pool_termination_ignores_support_that_could_be_chance() -> None:
    population = 500
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:8] = True
    stream = NON_RANDOM_POOL.start(population, 7, np.random.default_rng(10))
    criterion = TerminationCriterion(max_iterations=5000)
    assert stream.update(is_inlier, criterion, RejectionHistory.none()) == 5000
    assert isinstance(stream, ProsacStream)
    assert stream.fixed_pool_size is None


def test_prosac_probabilities_are_validated() -> None:
    with pytest.raises(ValueError, match="chance_consistency"):
        _ = ProsacSampler(chance_consistency=0.0)
    with pytest.raises(ValueError, match="significance"):
        _ = ProsacSampler(significance=0.7)


def test_non_random_pool_termination_fixes_the_pool_it_selects() -> None:
    # The scenario of the audit: Chum and Matas' criterion needs a few hundred samples,
    # while growing the pool forever never meets it before the cap.
    generator = np.random.default_rng(0)
    population = 1000
    sample_size = 7
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:300] = generator.random(300) < 0.5
    is_inlier[300:] = generator.random(700) < 0.05
    stream = NON_RANDOM_POOL.start(population, sample_size, generator)
    assert isinstance(stream, ProsacStream)
    criterion = TerminationCriterion(confidence=0.99, max_iterations=10_000)
    _ = stream.sample(64)
    required = stream.update(is_inlier, criterion, RejectionHistory.none())
    assert 64 < required < 1000
    pool = stream.fixed_pool_size
    assert pool is not None
    assert sample_size <= pool < population
    samples = stream.sample(required - 64)
    assert int(samples.max()) < pool
    drawn_inside = int(np.cumsum(stream.worst_rank_counts)[pool - 1])
    assert drawn_inside >= required - 64


def test_non_random_pool_termination_releases_a_fixed_pool_to_every_row() -> None:
    generator = np.random.default_rng(0)
    population = 1000
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:300] = generator.random(300) < 0.5
    stream = NON_RANDOM_POOL.start(population, 7, generator)
    assert isinstance(stream, ProsacStream)
    criterion = TerminationCriterion(confidence=0.99, max_iterations=10_000)
    _ = stream.sample(64)
    _ = stream.update(is_inlier, criterion, RejectionHistory.none())
    assert stream.fixed_pool_size is not None
    # A model no pool supports beyond chance releases the pool rather than regrowing it.
    _ = stream.update(np.zeros(population, dtype=np.bool_), criterion, RejectionHistory.none())
    assert stream.fixed_pool_size == population


def test_prosac_without_support_needs_the_iteration_cap() -> None:
    stream = NON_RANDOM_POOL.start(200, 4, np.random.default_rng(0))
    criterion = TerminationCriterion(confidence=0.99, max_iterations=5000)
    _ = stream.sample(16)
    required = stream.update(np.zeros(200, dtype=np.bool_), criterion, RejectionHistory.none())
    assert required == 5000
    assert isinstance(stream, ProsacStream)
    assert stream.fixed_pool_size is None


def test_prosac_sampler_keeps_a_private_read_only_ordering() -> None:
    ordering = np.arange(10, dtype=np.intp)[::-1].copy()
    sampler = ProsacSampler(ordering=ordering)
    ordering[0] = 0
    assert sampler.ordering is not None
    assert int(sampler.ordering[0]) == 9
    assert not sampler.ordering.flags.writeable


def test_prosac_counts_samples_by_their_worst_ranked_row() -> None:
    stream = ProsacSampler().start(100, 3, np.random.default_rng(11))
    assert isinstance(stream, ProsacStream)
    samples = stream.sample(500)
    np.testing.assert_array_equal(
        stream.worst_rank_counts, np.bincount(samples.max(axis=1), minlength=100)
    )


def test_prosac_schedule_is_built_once_per_configuration() -> None:
    first = ProsacSchedule.build(400, 4, 200_000, 0.05, 0.05)
    second = ProsacSampler().start(400, 4, np.random.default_rng(0))
    assert isinstance(second, ProsacStream)
    assert second.schedule is first
    assert not first.stage_boundaries.flags.writeable
    assert ProsacSchedule.build(400, 5, 200_000, 0.05, 0.05) is not first


def test_prosac_computes_the_non_random_counts_only_for_their_termination() -> None:
    # Their binomial tails cost more than the rest of a short run, and only the
    # termination by a non-random pool reads them.
    is_inlier = np.zeros(317, dtype=np.bool_)
    is_inlier[:100] = True
    criterion, history = TerminationCriterion(), RejectionHistory.none()
    full = ProsacSampler().start(317, 3, np.random.default_rng(0))
    assert isinstance(full, ProsacStream)
    _ = full.sample(10)
    _ = full.update(is_inlier, criterion, history)
    assert "minimum_inliers" not in vars(full.schedule)
    pool = NON_RANDOM_POOL.start(317, 3, np.random.default_rng(0))
    assert isinstance(pool, ProsacStream)
    assert pool.schedule is full.schedule
    _ = pool.sample(10)
    _ = pool.update(is_inlier, criterion, history)
    minimum_inliers = vars(pool.schedule)["minimum_inliers"]
    assert not minimum_inliers.flags.writeable
    expected = 3 + BinomialTail.critical_counts(np.arange(315), 0.05, 0.05)
    np.testing.assert_array_equal(minimum_inliers, expected)


def test_uniform_termination_discounts_rejected_good_models() -> None:
    population = 1000
    is_inlier = np.zeros(population, dtype=np.bool_)
    is_inlier[:300] = True
    stream = UniformSampler().start(population, 2, np.random.default_rng(0))
    criterion = TerminationCriterion()
    exact = stream.update(is_inlier, criterion, RejectionHistory.none())
    history = RejectionHistory(
        sample_counts=np.array([0], dtype=np.intp), rejection_probabilities=np.array([0.2])
    )
    assert stream.update(is_inlier, criterion, history) > exact


def test_consensus_sampling_builds_its_sampler() -> None:
    assert isinstance(ConsensusSampling.UNIFORM.build(), UniformSampler)
    assert not ConsensusSampling.UNIFORM.is_ranked
    ordering = np.array([2, 0, 1], dtype=np.intp)
    prosac = ConsensusSampling.PROSAC.build(ordering)
    assert isinstance(prosac, ProsacSampler)
    assert ConsensusSampling.PROSAC.is_ranked
    assert prosac.ordering is not None
    np.testing.assert_array_equal(prosac.ordering, ordering)
    unordered = ConsensusSampling.PROSAC.build()
    assert isinstance(unordered, ProsacSampler)
    assert unordered.ordering is None

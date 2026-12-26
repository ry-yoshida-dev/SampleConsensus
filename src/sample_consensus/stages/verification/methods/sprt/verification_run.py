"""``SprtVerificationRun``, the test with its adaptive parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array, IndexArray

from .....fitting.candidate import Candidate
from .....fitting.problem import FittingProblem
from ....evaluation.threshold_evaluator import ThresholdEvaluator
from ....termination.rejection_history import RejectionHistory
from ...verification_run import VerificationRun
from .design import SprtDesign

REDESIGN_TOLERANCE = 0.1


@dataclass
class SprtVerificationRun[DataT, ModelT](VerificationRun):
    """
    Wald's sequential test with exact loss pruning, applied to a whole batch at once.

    Rows are visited in an order shuffled once per run, in blocks that double in size,
    the first being the fewest rows that can reject a model at all. After each block
    every surviving hypothesis is checked twice, both decisions vectorised over the
    batch:

    - the sequential test rejects it when its log likelihood ratio exceeds ``log A``.
      Deciding at block ends rather than after every row can only lower the chance of
      rejecting a good model, so the bound the rejection history reports stays valid;
    - exact pruning drops it when its partial loss already reaches the best model's:
      row losses are non-negative, so the full loss could only be higher.

    A hypothesis that survives every row has a lower loss than the best model and is
    re-scored in the original row order.

    The test's parameters are estimated as the run goes (Chum and Matas, 2008):
    ``epsilon`` is the inlier ratio of the best model, and ``delta`` the fraction of
    rows rejected models accepted, seeded by the median inlier fraction of the
    hypotheses verified while no test was possible. A new design is made when
    ``epsilon`` changes or ``delta`` moves by more than ten percent, and each design
    counts the samples it verified, for termination.

    Attributes
    ----------
    problem : FittingProblem[DataT, ModelT]
        Rows, residual calculator and evaluator of the run.
    evaluator : ThresholdEvaluator
        The problem's evaluator, whose threshold decides each observation.
    model_cost : float
        ``t_M``, the cost of solving one sample in row verifications.
    permuted_rows : Float64Array
        The rows in the order they are visited.
    designs : list[SprtDesign]
        Designs used so far, the last one in use.
    sample_counts : list[int]
        Samples verified under each design.
    inlier_ratio : float
        ``epsilon`` of the best model, zero before the first.
    false_consistent_count : float
        Rows accepted by rejected models, plus the seed.
    false_tested_count : float
        Rows tested against rejected models, plus the seed.
    hypothesis_count : int
        Hypotheses verified so far.
    total_sample_count : int
        Samples verified so far.
    """

    problem: FittingProblem[DataT, ModelT]
    evaluator: ThresholdEvaluator
    model_cost: float
    permuted_rows: Float64Array
    designs: list[SprtDesign] = field(
        default_factory=lambda: [SprtDesign.inactive(inlier_ratio=0.0, false_inlier_ratio=1.0)]
    )
    sample_counts: list[int] = field(default_factory=lambda: [0])
    inlier_ratio: float = 0.0
    false_consistent_count: float = 0.0
    false_tested_count: float = 0.0
    hypothesis_count: int = 0
    total_sample_count: int = 0

    @property
    @override
    def design_count(self) -> int:
        """
        Number of designs used so far.

        Returns
        -------
        int
            At least one.
        """
        return len(self.designs)

    @override
    def verify(
        self,
        parameters: Float64Array,
        sample_count: int,
        best: Candidate | None,
    ) -> Candidate | None:
        """
        Screen the batch by the sequential test and the loss bound.

        Parameters
        ----------
        parameters : Float64Array
            Finite model parameters with a leading hypothesis axis.
        sample_count : int
            Number of minimal samples of the batch.
        best : Candidate | None
            Best model so far.

        Returns
        -------
        Candidate | None
            The batch's best surviving hypothesis, if one beats ``best``.
        """
        self.sample_counts[-1] += sample_count
        self.total_sample_count += sample_count
        hypothesis_count = int(parameters.shape[0])
        self.hypothesis_count += hypothesis_count
        if hypothesis_count == 0:
            return None
        design = self.designs[-1]
        bound = math.inf if best is None else best.loss
        if design.is_active:
            survivors, losses = self._screen(parameters, design, bound)
        else:
            survivors, losses = self._evaluate_fully(parameters)
        self._redesign(is_forced=False)
        is_better = losses < bound
        if not bool(np.any(is_better)):
            return None
        winner = int(survivors[is_better][np.argmin(losses[is_better])])
        candidate = self.problem.candidate(parameters[winner])
        return candidate if candidate.loss < bound else None

    @override
    def observe_best(self, inlier_count: int) -> None:
        """
        Re-design the test for the new best model's inlier ratio.

        Parameters
        ----------
        inlier_count : int
            Number of rows the new best model accepts.
        """
        data_count = self.problem.data_count
        ratio = min(inlier_count / data_count, 1.0 - 0.5 / data_count)
        if ratio != self.inlier_ratio:
            self.inlier_ratio = ratio
            self._redesign(is_forced=True)

    @override
    def rejection_history(self, inlier_count: int) -> RejectionHistory:
        """
        Rejection probability of every design for the best model's inlier ratio.

        Parameters
        ----------
        inlier_count : int
            Inlier count of the best model.

        Returns
        -------
        RejectionHistory
            Samples verified and rejection probability per design.
        """
        return RejectionHistory(
            sample_counts=np.array(self.sample_counts, dtype=np.intp),
            rejection_probabilities=SprtDesign.rejection_probabilities(
                self.designs, inlier_count / self.problem.data_count
            ),
        )

    def _screen(
        self,
        parameters: Float64Array,
        design: SprtDesign,
        bound: float,
    ) -> tuple[IndexArray, Float64Array]:
        """
        Run the sequential test and the loss bound over doubling blocks of rows.

        Parameters
        ----------
        parameters : Float64Array
            Hypotheses of the batch.
        design : SprtDesign
            The active design.
        bound : float
            Loss of the best model.

        Returns
        -------
        tuple[IndexArray, Float64Array]
            Indices of the hypotheses that survived every row, and their losses.
        """
        data_count = self.problem.data_count
        survivors = np.arange(parameters.shape[0], dtype=np.intp)
        losses = np.zeros(survivors.shape[0], dtype=np.float64)
        consistent = np.zeros(survivors.shape[0], dtype=np.intp)
        start = 0
        stop = min(design.minimum_rejection_length, data_count)
        while survivors.shape[0] > 0 and start < data_count:
            self._accumulate(parameters[survivors], start, stop, losses, consistent)
            log_ratio = (
                consistent * design.consistent_weight
                + (stop - consistent) * design.inconsistent_weight
            )
            is_rejected = log_ratio > design.log_decision_threshold
            if bool(np.any(is_rejected)):
                self.false_consistent_count += float(np.sum(consistent[is_rejected]))
                self.false_tested_count += float(stop * np.count_nonzero(is_rejected))
            is_kept = np.logical_not(is_rejected) & (losses < bound)
            survivors = survivors[is_kept]
            losses = losses[is_kept]
            consistent = consistent[is_kept]
            start, stop = stop, min(2 * stop, data_count)
        return survivors, losses

    def _evaluate_fully(self, parameters: Float64Array) -> tuple[IndexArray, Float64Array]:
        """
        Evaluate every hypothesis against every row, estimating ``delta`` from the batch.

        The batch median of the inlier counts stands for a bad model's, as most
        hypotheses of a batch are contaminated while the test is inactive.

        Parameters
        ----------
        parameters : Float64Array
            Hypotheses of the batch.

        Returns
        -------
        tuple[IndexArray, Float64Array]
            Indices of all hypotheses and their losses.
        """
        data_count = self.problem.data_count
        losses = np.zeros(parameters.shape[0], dtype=np.float64)
        consistent = np.zeros(parameters.shape[0], dtype=np.intp)
        self._accumulate(parameters, 0, data_count, losses, consistent)
        self.false_consistent_count += float(np.median(consistent))
        self.false_tested_count += float(data_count)
        return np.arange(parameters.shape[0], dtype=np.intp), losses

    def _accumulate(
        self,
        parameters: Float64Array,
        start: int,
        stop: int,
        losses: Float64Array,
        consistent: IndexArray,
    ) -> None:
        """
        Add the loss and the inlier count over one block of rows, in place.

        Parameters
        ----------
        parameters : Float64Array
            Hypotheses, aligned with ``losses`` and ``consistent``.
        start : int
            First row of the block, in visiting order.
        stop : int
            Row after the last.
        losses : Float64Array
            Partial losses to add to.
        consistent : IndexArray
            Inlier counts to add to.
        """
        block = self.permuted_rows[start:stop]
        chunk = self.problem.hypothesis_chunk(stop - start)
        for first in range(0, int(parameters.shape[0]), chunk):
            last = first + chunk
            residuals = self.problem.residual_calculator.calculate(parameters[first:last], block)
            losses[first:last] += self.evaluator.loss(residuals)
            consistent[first:last] += np.count_nonzero(self.evaluator.classify(residuals), axis=-1)

    def _redesign(self, is_forced: bool) -> None:
        """
        Make a new design from the current estimates when they have moved.

        Parameters
        ----------
        is_forced : bool
            Whether to make one even if ``delta`` is within ten percent of the design's,
            as after ``epsilon`` changed.
        """
        if self.false_tested_count <= 0.0 or not (is_forced or self.inlier_ratio > 0.0):
            # Without a model no design can be active, so only a new epsilon is worth one.
            return
        data_count = self.problem.data_count
        # Half a row keeps delta positive, so a consistent row never ends a test outright.
        false_ratio = min(
            max(self.false_consistent_count / self.false_tested_count, 0.5 / data_count), 1.0
        )
        current = self.designs[-1]
        is_moved = (
            abs(false_ratio - current.false_inlier_ratio)
            > REDESIGN_TOLERANCE * current.false_inlier_ratio
        )
        if not (is_forced or is_moved):
            return
        if false_ratio < self.inlier_ratio:
            # A design is only made after a batch with hypotheses, so both counts are positive.
            models_per_sample = self.hypothesis_count / self.total_sample_count
            design = SprtDesign.optimal(
                self.inlier_ratio, false_ratio, self.model_cost, models_per_sample
            )
        else:
            design = SprtDesign.inactive(self.inlier_ratio, false_ratio)
        self.designs.append(design)
        self.sample_counts.append(0)

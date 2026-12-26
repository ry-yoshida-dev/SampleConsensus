"""``RejectionHistory``, how often verification may have discarded a good model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray


@dataclass(frozen=True, eq=False)
class RejectionHistory:
    """
    How likely verification was to discard the model of an all-inlier sample, test by test.

    Exhaustive verification never discards a model it should keep. Wald's sequential
    test does, with a small probability ``alpha_i`` that depends on the test's design
    and on the true inlier ratio, and the design changes during a run as its estimates
    improve. The confidence that an all-inlier sample was drawn *and kept* after
    ``k_i`` samples under each design ``i`` is then ``1 - prod_i (1 - P (1 - alpha_i))^k_i``
    for an all-inlier probability ``P`` (Chum and Matas, 2008), which is what
    :meth:`~sample_consensus.TerminationCriterion.remaining_iterations` evaluates.

    Attributes
    ----------
    sample_counts : IndexArray
        ``k_i``, the samples verified under each design, oldest first; the last design
        is the one in use, shape ``(H,)``.
    rejection_probabilities : Float64Array
        ``alpha_i``, the probability that design ``i`` discards a model all of whose
        rows' inlier decisions follow the current inlier ratio, shape ``(H,)``.
    """

    sample_counts: IndexArray
    rejection_probabilities: Float64Array

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        counts = np.ascontiguousarray(self.sample_counts, dtype=np.intp).reshape(-1)
        probabilities = np.ascontiguousarray(
            self.rejection_probabilities, dtype=np.float64
        ).reshape(-1)
        if counts.shape != probabilities.shape:
            raise ValueError(
                "sample_counts and rejection_probabilities must align, got "
                + f"{counts.shape} and {probabilities.shape}"
            )
        if bool(np.any(counts < 0)):
            raise ValueError("sample counts must be non-negative")
        if not bool(np.all((probabilities >= 0.0) & (probabilities <= 1.0))):
            raise ValueError("rejection probabilities must lie in [0, 1]")
        object.__setattr__(self, "sample_counts", counts)
        object.__setattr__(self, "rejection_probabilities", probabilities)

    @classmethod
    def none(cls) -> RejectionHistory:
        """
        History of a verification that never rejects a good model.

        Returns
        -------
        RejectionHistory
            Empty history, under which the standard bound applies.
        """
        return cls(
            sample_counts=np.empty(0, dtype=np.intp),
            rejection_probabilities=np.empty(0, dtype=np.float64),
        )

    @property
    def current_rejection_probability(self) -> float:
        """
        Rejection probability of the design in use.

        Returns
        -------
        float
            ``alpha`` of the last design, zero for an empty history.
        """
        if self.rejection_probabilities.shape[0] == 0:
            return 0.0
        return float(self.rejection_probabilities[-1])

    @property
    def earlier_sample_count(self) -> int:
        """
        Samples verified under designs no longer in use.

        Returns
        -------
        int
            Sum of ``k_i`` over every design but the last.
        """
        return int(np.sum(self.sample_counts[:-1]))

    def coarsened(self) -> RejectionHistory:
        """
        Two-design summary: the designs no longer in use merged, and the current one.

        The merged design verified all their samples and keeps the largest of their
        rejection probabilities, which can only lengthen a run. It bounds the cost of
        termination for many pools at once, as PROSAC needs, by the two designs.

        Returns
        -------
        RejectionHistory
            At most two designs.
        """
        if self.rejection_probabilities.shape[0] <= 2:
            return self
        return RejectionHistory(
            sample_counts=np.array(
                [self.earlier_sample_count, int(self.sample_counts[-1])], dtype=np.intp
            ),
            rejection_probabilities=np.array(
                [
                    float(np.max(self.rejection_probabilities[:-1])),
                    self.current_rejection_probability,
                ]
            ),
        )

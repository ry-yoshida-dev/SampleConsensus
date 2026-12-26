from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from sample_consensus import Float64Array
from tests.line.solver import LineSolver


@dataclass(frozen=True)
class WarmStartLineSolver(LineSolver):
    """
    Line solver that records the starting model of every weighted fit.

    Attributes
    ----------
    initials : list[Float64Array | None]
        ``initial`` of each ``solve_weighted`` call, in call order.
    """

    initials: list[Float64Array | None] = field(default_factory=list)

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Record ``initial``, then fit as ``LineSolver`` does.

        Parameters
        ----------
        rows : Float64Array
            Positions with shape ``(N, 2)``.
        weights : Float64Array
            Non-negative weights with shape ``(N,)``.
        initial : Float64Array | None
            Current best line.

        Returns
        -------
        Float64Array | None
            Coefficients with shape ``(3,)``, or ``None``.
        """
        self.initials.append(initial)
        return super().solve_weighted(rows, weights, initial)

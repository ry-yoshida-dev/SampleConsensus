from __future__ import annotations

from dataclasses import dataclass
from typing import override

from sample_consensus import Float64Array
from tests.line.solver import LineSolver


@dataclass(frozen=True)
class UnfittableLineSolver(LineSolver):
    """
    Line solver whose weighted fits all fail, as an iterative solver may diverge.

    Attributes
    ----------
    failure : Float64Array | None
        What a failed fit returns: ``None`` or non-finite coefficients.
    """

    failure: Float64Array | None = None

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fail, whatever the points are.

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
            ``failure``.
        """
        return self.failure

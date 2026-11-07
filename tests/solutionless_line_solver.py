from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from sample_consensus import Float64Array
from tests.line_solver import LineSolver


@dataclass(frozen=True)
class SolutionlessLineSolver(LineSolver):
    """
    Line solver whose minimal samples never yield a model, as a sample may have none.
    """

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Return no hypotheses for any sample.

        Parameters
        ----------
        samples : Float64Array
            Point pairs with shape ``(B, 2, 2)``.

        Returns
        -------
        Float64Array
            Empty coefficients with shape ``(0, 3)``.
        """
        return np.empty((0, 3), dtype=np.float64)

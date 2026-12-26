from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from sample_consensus import Float64Array, ResidualCalculator


@dataclass(frozen=True)
class LineResidualCalculator(ResidualCalculator):
    """
    Perpendicular distance from points to lines computed by ``LineSolver``.

    The lines' unit normal makes ``|a x + b y + c|`` the perpendicular distance.
    """

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """
        A line has codimension one in the plane.

        Returns
        -------
        int
            One.
        """
        return 1

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Perpendicular distance from every point to every line.

        Parameters
        ----------
        parameters : Float64Array
            Coefficients with shape ``(K, 3)``.
        rows : Float64Array
            Positions with shape ``(N, 2)``.

        Returns
        -------
        Float64Array
            Distances with shape ``(K, N)``.
        """
        distances: Float64Array = np.abs(parameters[:, :2] @ rows.T + parameters[:, 2:3])
        return distances

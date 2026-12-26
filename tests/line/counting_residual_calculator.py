from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from sample_consensus import Float64Array
from tests.line.residual_calculator import LineResidualCalculator


@dataclass(frozen=True)
class CountingLineResidualCalculator(LineResidualCalculator):
    """
    Line residual calculator that counts the residuals it computes.

    Attributes
    ----------
    counts : list[int]
        Residuals computed by each call, in call order.
    """

    counts: list[int] = field(default_factory=list)

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Count, then compute as ``LineResidualCalculator`` does.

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
        self.counts.append(int(parameters.shape[0]) * int(rows.shape[0]))
        return super().calculate(parameters, rows)

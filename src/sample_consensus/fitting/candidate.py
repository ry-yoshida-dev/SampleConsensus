"""``Candidate``, one scored hypothesis."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class Candidate:
    """
    One evaluated hypothesis: its parameters, residuals and loss.

    Attributes
    ----------
    parameters : Float64Array
        Parameters of one model, without the hypothesis axis.
    residuals : Float64Array
        Residual of every data row, shape ``(N,)``.
    loss : float
        Evaluator loss, lower being better.
    """

    parameters: Float64Array
    residuals: Float64Array
    loss: float

from __future__ import annotations

from abc import ABC, abstractmethod

from .type_alias import Float64Array


class ResidualCalculator(ABC):
    """
    Measures how far each data row lies from each model.

    Parameters arrive in the layout the paired :class:`~sample_consensus.Solver`
    produces. One kind of model may have several residual definitions — a homography's
    one-sided transfer error, symmetric transfer error or Sampson error — and each is a
    calculator of its own.
    """

    @abstractmethod
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Distance from every row to every model.

        Parameters
        ----------
        parameters : Float64Array
            Model parameters with a leading hypothesis axis of length ``K``.
        rows : Float64Array
            Data rows with shape ``(N, data_dimension)``.

        Returns
        -------
        Float64Array
            Non-negative residuals with shape ``(K, N)``, in the data's units. A row a
            model cannot map is ``inf``, never ``nan``.
        """

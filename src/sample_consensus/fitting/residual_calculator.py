"""``ResidualCalculator``, the interface measuring residuals and their degrees of freedom."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array


class ResidualCalculator(ABC):
    """
    Measures how far each data row lies from each model.

    Parameters arrive in the layout the paired :class:`~sample_consensus.Solver`
    produces. One kind of model may have several residual definitions — a homography's
    one-sided transfer error, symmetric transfer error or Sampson error — and each is a
    calculator of its own.
    """

    @property
    @abstractmethod
    def degrees_of_freedom(self) -> int:
        """
        Degrees of freedom of the residual.

        A residual is the length of the error that separates a measurement from the
        model, so under isotropic Gaussian noise it is chi-distributed with as many
        degrees of freedom as that error has components: the codimension of the set of
        measurements the model explains, within the space the residual is measured in.
        MAGSAC++ marginalises its loss over that chi distribution, so a wrong value
        misplaces the noise scale it assumes. Common values:

        - 1: point-to-line distance in the plane; point-to-plane distance; the
          Sampson or geometric distance of a correspondence to an epipolar constraint
          (fundamental or essential matrix), a single scalar equation.
        - 2: one-sided transfer error of a homography; reprojection error of a 3D
          point in an image; the angle between an observed ray and a predicted one.
        - 3: point-to-point distance in space, as in rigid registration.
        - 4: symmetric transfer error of a homography, two 2D errors stacked.

        Returns
        -------
        int
            Positive number of independent error components.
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

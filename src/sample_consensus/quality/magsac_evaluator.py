from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import override

import numpy as np

from ..special import ChiDistribution, IncompleteGamma
from ..type_alias import BoolArray, Float64Array
from .model_evaluator import ModelEvaluator

NOISE_QUANTILE = 0.99
TABLE_SIZE = 4097


@dataclass(frozen=True, eq=False)
class MagsacEvaluator(ModelEvaluator):
    """
    MAGSAC++ loss and weights, marginalised over the noise scale.

    The residual of an inlier with noise scale ``sigma`` is modelled as chi-distributed
    with ``nu`` degrees of freedom, truncated at ``k * sigma`` where ``k`` is the 0.99
    quantile. Marginalising over ``sigma ~ U(0, sigma_max)``, with ``u = r^2 /
    (2 sigma_max^2)``, ``a = (nu - 1) / 2`` and ``U = k^2 / 2``, gives

    - the IRLS weight ``w(u) ∝ Gamma(a, u) - Gamma(a, U)``, and
    - the loss whose derivative ``rho'(r) = r w(r)`` makes it the M-estimator those
      weights minimise, ``rho(u) ∝ gamma(a + 1, u) + u (Gamma(a, u) - Gamma(a, U))``.

    Both flatten out at ``u = U``, which is ``r = maximum_threshold``. The loss is
    divided by its value there, so an outlier costs one and the total reads as an
    effective outlier count like RANSAC's and MSAC's. The weights are divided by their
    value at zero residual, so they lie in ``[0, 1]``.

    Evaluating incomplete gamma functions takes an iterative series, too slow for a
    loss computed for every hypothesis against every row. Both functions are therefore
    tabulated once on a uniform grid of residuals and linearly interpolated. As
    functions of ``r`` rather than ``u`` they are smooth down to zero for every ``nu``,
    so the interpolation error stays below ``1e-6``; the exact values remain available
    through :meth:`exact_loss` and :meth:`exact_weights`.

    Attributes
    ----------
    threshold : float
        Largest residual of a row classified as an inlier.
    maximum_threshold : float
        Largest residual with non-zero weight, ``k * sigma_max``, at least
        ``threshold``.
    degrees_of_freedom : int
        ``nu``, at least two.
    """

    threshold: float
    maximum_threshold: float
    degrees_of_freedom: int
    maximum_sigma: float = field(init=False)
    residual_grid: Float64Array = field(init=False, repr=False)
    loss_table: Float64Array = field(init=False, repr=False)
    weight_table: Float64Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.maximum_threshold < self.threshold:
            raise ValueError(
                f"maximum_threshold {self.maximum_threshold} is below threshold {self.threshold}"
            )
        if self.degrees_of_freedom < 2:
            raise ValueError(
                "MAGSAC++ needs residuals with at least 2 degrees of freedom, got "
                + f"{self.degrees_of_freedom}"
            )
        quantile = ChiDistribution(self.degrees_of_freedom).quantile(NOISE_QUANTILE)
        object.__setattr__(self, "maximum_sigma", self.maximum_threshold / quantile)
        grid = np.linspace(0.0, self.maximum_threshold, TABLE_SIZE)
        object.__setattr__(self, "residual_grid", grid)
        object.__setattr__(self, "loss_table", self.exact_loss(grid))
        object.__setattr__(self, "weight_table", self.exact_weights(grid))

    @property
    def order(self) -> float:
        """
        Order ``a = (nu - 1) / 2`` of the incomplete gamma functions.

        Returns
        -------
        float
            Positive half-integer or integer.
        """
        return 0.5 * (self.degrees_of_freedom - 1)

    @property
    def truncation(self) -> float:
        """
        ``U = k^2 / 2``, the value of ``u`` at ``maximum_threshold``.

        Returns
        -------
        float
            Positive truncation point.
        """
        quantile = self.maximum_threshold / self.maximum_sigma
        return 0.5 * quantile * quantile

    @override
    def loss(self, residuals: Float64Array) -> Float64Array:
        """
        Marginalised loss summed over the rows, per hypothesis.

        Parameters
        ----------
        residuals : Float64Array
            Residuals with shape ``(K, N)``.

        Returns
        -------
        Float64Array
            Loss per hypothesis, shape ``(K,)``, between zero and ``N``.
        """
        per_row = np.interp(residuals, self.residual_grid, self.loss_table, right=1.0)
        return np.sum(per_row, axis=-1)

    @override
    def classify(self, residuals: Float64Array) -> BoolArray:
        """
        Accept the rows within the classification threshold.

        Rows between ``threshold`` and ``maximum_threshold`` still pull on the fit with
        a small weight, but are not reported as inliers: the marginalisation range is
        deliberately generous, and a mask that generous would admit outliers.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        BoolArray
            ``residuals <= threshold``.
        """
        return residuals <= self.threshold

    @override
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Marginalised IRLS weights, the core of sigma-consensus++.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of one model, shape ``(N,)``.

        Returns
        -------
        Float64Array
            Weights in ``[0, 1]``, one at zero residual and zero beyond
            ``maximum_threshold``.
        """
        return np.interp(residuals, self.residual_grid, self.weight_table, right=0.0)

    def exact_loss(self, residuals: Float64Array) -> Float64Array:
        """
        Per-row loss evaluated from the incomplete gamma functions.

        Parameters
        ----------
        residuals : Float64Array
            Non-negative residuals of any shape.

        Returns
        -------
        Float64Array
            Loss in ``[0, 1]``, one from ``maximum_threshold`` on.
        """
        normalized = self._normalized_square(residuals)
        is_supported = normalized < self.truncation
        supported = normalized[is_supported]
        losses = np.ones_like(normalized)
        bound = self._upper_gamma(self.truncation)
        outlier_loss = float(
            IncompleteGamma.lower(self.order + 1.0, np.array([self.truncation]))[0]
        )
        losses[is_supported] = (
            IncompleteGamma.lower(self.order + 1.0, supported)
            + supported * (IncompleteGamma.upper(self.order, supported) - bound)
        ) / outlier_loss
        return losses

    def exact_weights(self, residuals: Float64Array) -> Float64Array:
        """
        Per-row weights evaluated from the incomplete gamma functions.

        Parameters
        ----------
        residuals : Float64Array
            Non-negative residuals of any shape.

        Returns
        -------
        Float64Array
            Weights in ``[0, 1]``, zero from ``maximum_threshold`` on.
        """
        normalized = self._normalized_square(residuals)
        is_supported = normalized < self.truncation
        weights = np.zeros_like(normalized)
        bound = self._upper_gamma(self.truncation)
        peak = math.gamma(self.order) - bound
        weights[is_supported] = (
            IncompleteGamma.upper(self.order, normalized[is_supported]) - bound
        ) / peak
        return weights

    def _normalized_square(self, residuals: Float64Array) -> Float64Array:
        """
        Map residuals to ``u = r^2 / (2 sigma_max^2)``.

        Parameters
        ----------
        residuals : Float64Array
            Residuals of any shape.

        Returns
        -------
        Float64Array
            ``u`` with the shape of ``residuals``.
        """
        scaled = np.asarray(residuals, dtype=np.float64) / self.maximum_sigma
        return 0.5 * scaled * scaled

    def _upper_gamma(self, value: float) -> float:
        """
        ``Gamma(a, value)`` for one value.

        Parameters
        ----------
        value : float
            Non-negative argument.

        Returns
        -------
        float
            Upper incomplete gamma function of order ``a``.
        """
        return float(IncompleteGamma.upper(self.order, np.array([value]))[0])

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array

from ...special import ChiDistribution, IncompleteGamma, UniformGridFunction
from ...special.incomplete_gamma import EULER_GAMMA
from ..threshold_evaluator import ThresholdEvaluator

NOISE_QUANTILE = 0.99
TABLE_SIZE = 4097
# Table steps near zero over which the weight with one degree of freedom is split into
# a smooth tabulated part and its logarithm; beyond them linear interpolation of the
# whole weight errs below 1e-6.
NEAR_WEIGHT_STEPS = 128


@dataclass(frozen=True, eq=False)
class MagsacEvaluator(ThresholdEvaluator):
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

    With one degree of freedom, ``a = 0`` and the weight ``E1(u) - E1(U)`` grows like
    ``-log r`` as the residual vanishes: a marginal over ever smaller noise scales
    favours exact fits without bound. The loss stays finite and smooth, but the weight
    is clipped at ``weight_floor``, half a table step, below which every row weighs one.
    The clip touches only rows a model fits to within 1/8192 of ``maximum_threshold``,
    the rows of its own minimal sample among them.

    Evaluating incomplete gamma functions takes an iterative series, too slow for a
    loss computed for every hypothesis against every row. Both functions are therefore
    tabulated once on a uniform grid of residuals and interpolated by direct indexing
    (:class:`~sample_consensus.UniformGridFunction`). As functions of ``r`` rather than
    ``u`` they are smooth down to zero, so the interpolation error stays below ``1e-6``.
    The one exception, the logarithmic weight with one degree of freedom, is split over
    the first ``NEAR_WEIGHT_STEPS`` table steps, where interpolation would err more:
    ``E1(u) = -log u + (E1(u) + log u)`` with a second term smooth in ``r``, so a near
    table holds the weight plus ``log_weight_slope * log r`` and :meth:`weights` takes
    the logarithm back off, on the few rows a model fits that closely. The exact values
    remain available through :meth:`exact_loss` and :meth:`exact_weights`.

    Attributes
    ----------
    threshold : float
        Largest residual of a row classified as an inlier.
    maximum_threshold : float
        Largest residual with non-zero weight, ``k * sigma_max``, at least
        ``threshold``.
    degrees_of_freedom : int
        ``nu``, at least one: the residual's degrees of freedom, as declared by
        :attr:`~sample_consensus.ResidualCalculator.degrees_of_freedom`.
    maximum_sigma : float
        ``sigma_max``, derived.
    weight_floor : float
        Residual below which the weight is clipped: zero for ``nu >= 2``, half a table
        step for ``nu = 1``, derived.
    loss_function : UniformGridFunction
        Tabulated per-row loss, derived.
    weight_function : UniformGridFunction
        Tabulated weight, derived.
    log_weight_slope : float
        Coefficient of ``-log r`` in the weight: positive for ``nu = 1``, zero
        otherwise, derived.
    near_weight_function : UniformGridFunction | None
        Tabulated weight plus ``log_weight_slope * log r`` over the first
        ``NEAR_WEIGHT_STEPS`` table steps for ``nu = 1``, ``None`` otherwise, derived.
    """

    maximum_threshold: float
    degrees_of_freedom: int
    maximum_sigma: float = field(init=False)
    weight_floor: float = field(init=False)
    loss_function: UniformGridFunction = field(init=False, repr=False)
    weight_function: UniformGridFunction = field(init=False, repr=False)
    log_weight_slope: float = field(init=False, repr=False)
    near_weight_function: UniformGridFunction | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.maximum_threshold < self.threshold:
            raise ValueError(
                f"maximum_threshold {self.maximum_threshold} is below threshold {self.threshold}"
            )
        if self.degrees_of_freedom < 1:
            raise ValueError(
                "MAGSAC++ needs residuals with at least 1 degree of freedom, got "
                + f"{self.degrees_of_freedom}"
            )
        quantile = ChiDistribution(self.degrees_of_freedom).quantile(NOISE_QUANTILE)
        object.__setattr__(self, "maximum_sigma", self.maximum_threshold / quantile)
        floor = 0.5 * self.maximum_threshold / (TABLE_SIZE - 1) if self.order == 0.0 else 0.0
        object.__setattr__(self, "weight_floor", floor)
        object.__setattr__(
            self,
            "loss_function",
            UniformGridFunction.tabulate(self.exact_loss, self.maximum_threshold, TABLE_SIZE),
        )
        object.__setattr__(
            self,
            "weight_function",
            UniformGridFunction.tabulate(self.exact_weights, self.maximum_threshold, TABLE_SIZE),
        )
        slope = 0.0
        near_function: UniformGridFunction | None = None
        if self.order == 0.0:
            # w = (E1(u) - E1(U)) / P with u = r^2 / (2 sigma^2), so w + (2 / P) log r is
            # (E1(u) + log u + log(2 sigma^2) - E1(U)) / P, smooth down to r = 0.
            bound = self._upper_gamma(self.truncation)
            peak = self._upper_gamma(float(self._normalized_square(np.array(floor))))
            slope = 2.0 / (peak - bound)
            offset = (math.log(2.0 * self.maximum_sigma**2) - bound) / (peak - bound)
            near_end = NEAR_WEIGHT_STEPS * self.maximum_threshold / (TABLE_SIZE - 1)
            near_function = UniformGridFunction.tabulate(
                lambda residuals: (
                    offset + self._smooth_exponential_integral(residuals) * (0.5 * slope)
                ),
                near_end,
                NEAR_WEIGHT_STEPS + 1,
            )
        object.__setattr__(self, "log_weight_slope", slope)
        object.__setattr__(self, "near_weight_function", near_function)

    @property
    def order(self) -> float:
        """
        Order ``a = (nu - 1) / 2`` of the incomplete gamma functions.

        Returns
        -------
        float
            Non-negative half-integer or integer.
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
        return self.loss_function.row_sums(residuals)

    @override
    def weights(self, residuals: Float64Array) -> Float64Array:
        """
        Marginalised IRLS weights, the core of sigma-consensus++.

        Rows between ``threshold`` and ``maximum_threshold`` still pull on the fit with
        a small weight, but are not reported as inliers by :meth:`classify`: the
        marginalisation range is deliberately generous, and a mask that generous would
        admit outliers.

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
        weights = self.weight_function(residuals)
        if self.near_weight_function is not None:
            is_near = residuals < self.near_weight_function.end
            near = residuals[is_near]
            weights[is_near] = np.minimum(
                self.near_weight_function(near)
                - self.log_weight_slope * np.log(np.maximum(near, self.weight_floor)),
                1.0,
            )
        return weights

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
        is_positive = supported > 0.0
        positive = supported[is_positive]
        bound = self._upper_gamma(self.truncation)
        tail_term = np.zeros_like(supported)
        tail_term[is_positive] = positive * (IncompleteGamma.upper(self.order, positive) - bound)
        outlier_loss = float(
            IncompleteGamma.lower(self.order + 1.0, np.array([self.truncation]))[0]
        )
        losses = np.ones_like(normalized)
        losses[is_supported] = (
            IncompleteGamma.lower(self.order + 1.0, supported) + tail_term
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
            Weights in ``[0, 1]``, one up to ``weight_floor`` and zero from
            ``maximum_threshold`` on.
        """
        normalized = self._normalized_square(np.maximum(residuals, self.weight_floor))
        is_supported = normalized < self.truncation
        weights = np.zeros_like(normalized)
        bound = self._upper_gamma(self.truncation)
        peak = self._upper_gamma(float(self._normalized_square(np.array(self.weight_floor))))
        weights[is_supported] = (
            IncompleteGamma.upper(self.order, normalized[is_supported]) - bound
        ) / (peak - bound)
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

    def _smooth_exponential_integral(self, residuals: Float64Array) -> Float64Array:
        """
        ``E1(u) + log u``, the smooth part of the exponential integral, at ``u(r)``.

        Parameters
        ----------
        residuals : Float64Array
            Non-negative residuals of any shape.

        Returns
        -------
        Float64Array
            ``E1(u) + log u``, ``-gamma`` at zero residual.
        """
        normalized = self._normalized_square(residuals)
        values = np.full_like(normalized, -EULER_GAMMA)
        is_positive = normalized > 0.0
        positive = normalized[is_positive]
        values[is_positive] = IncompleteGamma.upper(0.0, positive) + np.log(positive)
        return values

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

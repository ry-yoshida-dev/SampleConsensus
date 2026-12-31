"""``MagsacEvaluator``, the bound evaluator, rescaled from the shared kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array

from .....special import UniformGridFunction
from ...threshold_evaluator import ThresholdEvaluator
from .kernel import MagsacKernel


@dataclass(frozen=True, eq=False)
class MagsacEvaluator(ThresholdEvaluator):
    """
    MAGSAC++ loss and weights, marginalised over the noise scale.

    The loss and weights are those of :class:`~sample_consensus.MagsacKernel`: the
    residual of an inlier is chi-distributed with ``nu`` degrees of freedom at a noise
    scale marginalised over ``U(0, sigma_max)``, and both functions flatten out at
    ``r = maximum_threshold = k * sigma_max``. The loss is one from there on, so the
    total reads as an effective outlier count like RANSAC's and MSAC's, and the weights
    lie in ``[0, 1]``.

    The functions depend on ``maximum_threshold`` ``R`` only through ``r / R``:
    ``rho_R(r) = rho_1(r / R)`` and ``w_R(r) = w_1(r / R)``. Binding therefore never
    tabulates. It fetches the kernel tabulated once per ``nu`` on ``s = r / R`` in
    ``[0, 1]`` and stretches its read-only tables to ``R``
    (:meth:`~sample_consensus.UniformGridFunction.rescaled`), which takes microseconds,
    so an evaluator per threshold costs nothing worth caching. Evaluation interpolates
    on residuals directly, at the cost of the unscaled tables, within ``1e-6`` of the
    exact functions; :meth:`exact_loss` and :meth:`exact_weights` remain available.

    With one degree of freedom, the weight grows like ``-log r`` as the residual
    vanishes, so it is clipped at ``weight_floor``, half a table step, below which every
    row weighs one: the clip touches only rows a model fits to within 1/8192 of
    ``maximum_threshold``, the rows of its own minimal sample among them. Over the
    first table steps the weight is interpolated as a smooth part,
    ``near_weight_function``, minus ``log_weight_slope * log(r / R)``, which is exact
    in the logarithm.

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
    kernel : MagsacKernel
        The shared kernel of ``nu`` on the normalised residual axis, derived.
    maximum_sigma : float
        ``sigma_max = maximum_threshold / k``, derived.
    weight_floor : float
        Residual below which the weight is clipped: zero for ``nu >= 2``, half a table
        step for ``nu = 1``, derived.
    loss_function : UniformGridFunction
        Tabulated per-row loss over residuals up to ``maximum_threshold``, derived.
    weight_function : UniformGridFunction
        Tabulated weight over residuals up to ``maximum_threshold``, derived.
    log_weight_slope : float
        Coefficient of ``-log(r / R)`` in the weight: positive for ``nu = 1``, zero
        otherwise, derived.
    near_weight_function : UniformGridFunction | None
        Tabulated weight plus ``log_weight_slope * log(r / R)`` over the first table
        steps for ``nu = 1``, ``None`` otherwise, derived.
    """

    maximum_threshold: float
    degrees_of_freedom: int
    kernel: MagsacKernel = field(init=False, repr=False)
    maximum_sigma: float = field(init=False)
    weight_floor: float = field(init=False)
    loss_function: UniformGridFunction = field(init=False, repr=False)
    weight_function: UniformGridFunction = field(init=False, repr=False)
    log_weight_slope: float = field(init=False, repr=False)
    near_weight_function: UniformGridFunction | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        if self.maximum_threshold < self.threshold:
            raise ValueError(
                f"maximum_threshold {self.maximum_threshold} is below threshold {self.threshold}"
            )
        if self.degrees_of_freedom < 1:
            raise ValueError(
                "MAGSAC++ needs residuals with at least 1 degree of freedom, got "
                + f"{self.degrees_of_freedom}"
            )
        kernel = MagsacKernel.from_degrees_of_freedom(self.degrees_of_freedom)
        scale = self.maximum_threshold
        near_function = kernel.near_weight_function
        object.__setattr__(self, "kernel", kernel)
        object.__setattr__(self, "maximum_sigma", scale / kernel.quantile)
        object.__setattr__(self, "weight_floor", kernel.weight_floor * scale)
        object.__setattr__(self, "loss_function", kernel.loss_function.rescaled(scale))
        object.__setattr__(self, "weight_function", kernel.weight_function.rescaled(scale))
        object.__setattr__(self, "log_weight_slope", kernel.log_weight_slope)
        object.__setattr__(
            self,
            "near_weight_function",
            None if near_function is None else near_function.rescaled(near_function.end * scale),
        )

    @property
    def order(self) -> float:
        """
        Order ``a = (nu - 1) / 2`` of the incomplete gamma functions.

        Returns
        -------
        float
            Non-negative half-integer or integer.
        """
        return self.kernel.order

    @property
    def truncation(self) -> float:
        """
        ``U = k^2 / 2``, the value of ``u = r^2 / (2 sigma_max^2)`` at ``maximum_threshold``.

        Returns
        -------
        float
            Positive truncation point.
        """
        return self.kernel.truncation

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
                - self.log_weight_slope
                * np.log(np.maximum(near, self.weight_floor) / self.maximum_threshold),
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
        return self.kernel.exact_loss(
            np.asarray(residuals, dtype=np.float64) / self.maximum_threshold
        )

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
        return self.kernel.exact_weights(
            np.asarray(residuals, dtype=np.float64) / self.maximum_threshold
        )

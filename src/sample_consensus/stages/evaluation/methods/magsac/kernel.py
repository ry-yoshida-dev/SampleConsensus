"""``MagsacKernel``, the loss and weight on the normalised residual."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array

from .....special.chi_distribution import ChiDistribution
from .....special.incomplete_gamma import EULER_GAMMA, IncompleteGamma
from .....special.uniform_grid_function import UniformGridFunction

NOISE_QUANTILE = 0.99
TABLE_SIZE = 4097
# Table steps near zero over which the weight with one degree of freedom is split into
# a smooth tabulated part and its logarithm; beyond them linear interpolation of the
# whole weight errs below 1e-6.
NEAR_WEIGHT_STEPS = 128


@dataclass(frozen=True, eq=False)
class MagsacKernel:
    """
    MAGSAC++ loss and weight as functions of the normalised residual, for one ``nu``.

    The residual of an inlier with noise scale ``sigma`` is modelled as chi-distributed
    with ``nu`` degrees of freedom, truncated at ``k * sigma`` where ``k`` is the 0.99
    quantile. Marginalising over ``sigma ~ U(0, sigma_max)``, with ``u = r^2 /
    (2 sigma_max^2)``, ``a = (nu - 1) / 2`` and ``U = k^2 / 2``, gives

    - the IRLS weight ``w(u) ∝ Gamma(a, u) - Gamma(a, U)``, and
    - the loss whose derivative ``rho'(r) = r w(r)`` makes it the M-estimator those
      weights minimise, ``rho(u) ∝ gamma(a + 1, u) + u (Gamma(a, u) - Gamma(a, U))``.

    Both flatten out at ``u = U``, which is ``r = R = k sigma_max``, the maximum
    threshold. The loss is divided by its value there, so an outlier costs one; the
    weight is divided by its value at zero residual, so it lies in ``[0, 1]``.

    **Scaling laws.** ``u = U s^2`` with the normalised residual ``s = r / R``, so once
    both functions are normalised as above, ``R`` enters only through ``s``:

    - ``rho_R(r) = rho_1(r / R)`` and ``w_R(r) = w_1(r / R)`` exactly, for every
      ``R > 0``;
    - ``sigma_max = R / k``, and the weight floor below scales as ``R * s_floor``.

    Neither the inlier threshold nor the marginalisation factor enters on its own, so
    one kernel per ``nu``, tabulated on ``s`` in ``[0, 1]``, serves every evaluator:
    :meth:`of` caches it, and an evaluator rescales its read-only tables to its own
    ``R`` in microseconds (:meth:`UniformGridFunction.rescaled`).

    With one degree of freedom, ``a = 0`` and the weight ``E1(u) - E1(U)`` grows like
    ``-log s`` as the residual vanishes: a marginal over ever smaller noise scales
    favours exact fits without bound. The loss stays finite and smooth, but the weight
    is clipped at ``weight_floor``, half a table step, below which every row weighs one.

    Evaluating incomplete gamma functions takes an iterative series, too slow for a
    loss computed for every hypothesis against every row. Both functions are therefore
    tabulated on a uniform grid of ``s`` and interpolated by direct indexing. As
    functions of ``s`` rather than ``u`` they are smooth down to zero, so the
    interpolation error stays below ``1e-6``. The one exception, the logarithmic weight
    with one degree of freedom, is split over the first ``NEAR_WEIGHT_STEPS`` table
    steps, where interpolation would err more: ``E1(u) = -log u + (E1(u) + log u)`` with
    a second term smooth in ``s``, so a near table holds the weight plus
    ``log_weight_slope * log s``, from which the evaluator takes the logarithm back off
    on the few rows a model fits that closely. The weight being ``(E1(u) - E1(U)) / P``,
    the slope is ``2 / P``.

    Attributes
    ----------
    degrees_of_freedom : int
        ``nu``, at least one.
    quantile : float
        ``k``, the 0.99 quantile of the chi distribution, derived.
    weight_floor : float
        Normalised residual below which the weight is clipped: zero for ``nu >= 2``,
        half a table step for ``nu = 1``, derived.
    loss_function : UniformGridFunction
        Tabulated loss over ``s`` in ``[0, 1]``, derived.
    weight_function : UniformGridFunction
        Tabulated weight over ``s`` in ``[0, 1]``, derived.
    log_weight_slope : float
        Coefficient of ``-log s`` in the weight: positive for ``nu = 1``, zero
        otherwise, derived.
    near_weight_function : UniformGridFunction | None
        Tabulated weight plus ``log_weight_slope * log s`` over the first
        ``NEAR_WEIGHT_STEPS`` table steps for ``nu = 1``, ``None`` otherwise, derived.
    """

    degrees_of_freedom: int
    quantile: float = field(init=False)
    weight_floor: float = field(init=False)
    loss_function: UniformGridFunction = field(init=False, repr=False)
    weight_function: UniformGridFunction = field(init=False, repr=False)
    log_weight_slope: float = field(init=False, repr=False)
    near_weight_function: UniformGridFunction | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        if self.degrees_of_freedom < 1:
            raise ValueError(
                "MAGSAC++ needs residuals with at least 1 degree of freedom, got "
                + f"{self.degrees_of_freedom}"
            )
        object.__setattr__(
            self, "quantile", ChiDistribution(self.degrees_of_freedom).quantile(NOISE_QUANTILE)
        )
        floor = 0.5 / (TABLE_SIZE - 1) if self.order == 0.0 else 0.0
        object.__setattr__(self, "weight_floor", floor)
        object.__setattr__(
            self, "loss_function", UniformGridFunction.tabulate(self.exact_loss, 1.0, TABLE_SIZE)
        )
        object.__setattr__(
            self,
            "weight_function",
            UniformGridFunction.tabulate(self.exact_weights, 1.0, TABLE_SIZE),
        )
        slope = 0.0
        near_function: UniformGridFunction | None = None
        if self.order == 0.0:
            # w = (E1(u) - E1(U)) / P with u = U s^2, so w + (2 / P) log s is
            # (E1(u) + log u - log U - E1(U)) / P, smooth down to s = 0.
            bound = self._upper_gamma(self.truncation)
            peak = self._upper_gamma(float(self._normalized_square(np.array(floor))))
            slope = 2.0 / (peak - bound)
            offset = (-math.log(self.truncation) - bound) / (peak - bound)
            near_function = UniformGridFunction.tabulate(
                lambda normalized: (
                    offset + self._smooth_exponential_integral(normalized) * (0.5 * slope)
                ),
                NEAR_WEIGHT_STEPS / (TABLE_SIZE - 1),
                NEAR_WEIGHT_STEPS + 1,
            )
        object.__setattr__(self, "log_weight_slope", slope)
        object.__setattr__(self, "near_weight_function", near_function)

    @classmethod
    @functools.cache
    def from_degrees_of_freedom(cls, degrees_of_freedom: int) -> MagsacKernel:
        """
        Return the shared kernel for ``degrees_of_freedom``, tabulated on first use.

        Tabulation evaluates the incomplete gamma functions on every node, a few
        milliseconds; later calls return the cached instance, whose tables are
        read-only and safe to share across evaluators and threads.

        Parameters
        ----------
        degrees_of_freedom : int
            ``nu``, at least one.

        Returns
        -------
        MagsacKernel
            The kernel, the same instance for equal ``degrees_of_freedom``.

        Raises
        ------
        ValueError
            If ``degrees_of_freedom`` is below one.
        """
        return cls(degrees_of_freedom)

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
        ``U = k^2 / 2``, the value of ``u`` at the maximum threshold.

        Returns
        -------
        float
            Positive truncation point.
        """
        return 0.5 * self.quantile * self.quantile

    def exact_loss(self, normalized: Float64Array) -> Float64Array:
        """
        Loss evaluated from the incomplete gamma functions.

        Parameters
        ----------
        normalized : Float64Array
            Non-negative normalised residuals ``s = r / R`` of any shape.

        Returns
        -------
        Float64Array
            Loss in ``[0, 1]``, one from ``s = 1`` on.
        """
        squares = self._normalized_square(normalized)
        is_supported = squares < self.truncation
        supported = squares[is_supported]
        is_positive = supported > 0.0
        positive = supported[is_positive]
        bound = self._upper_gamma(self.truncation)
        tail_term = np.zeros_like(supported)
        tail_term[is_positive] = positive * (IncompleteGamma.upper(self.order, positive) - bound)
        outlier_loss = float(
            IncompleteGamma.lower(self.order + 1.0, np.array([self.truncation]))[0]
        )
        losses = np.ones_like(squares)
        losses[is_supported] = (
            IncompleteGamma.lower(self.order + 1.0, supported) + tail_term
        ) / outlier_loss
        return losses

    def exact_weights(self, normalized: Float64Array) -> Float64Array:
        """
        Weights evaluated from the incomplete gamma functions.

        Parameters
        ----------
        normalized : Float64Array
            Non-negative normalised residuals ``s = r / R`` of any shape.

        Returns
        -------
        Float64Array
            Weights in ``[0, 1]``, one up to ``weight_floor`` and zero from ``s = 1`` on.
        """
        squares = self._normalized_square(np.maximum(normalized, self.weight_floor))
        is_supported = squares < self.truncation
        weights = np.zeros_like(squares)
        bound = self._upper_gamma(self.truncation)
        peak = self._upper_gamma(float(self._normalized_square(np.array(self.weight_floor))))
        weights[is_supported] = (
            IncompleteGamma.upper(self.order, squares[is_supported]) - bound
        ) / (peak - bound)
        return weights

    def _normalized_square(self, normalized: Float64Array) -> Float64Array:
        """
        Map normalised residuals to ``u = U s^2``.

        Parameters
        ----------
        normalized : Float64Array
            Normalised residuals of any shape.

        Returns
        -------
        Float64Array
            ``u`` with the shape of ``normalized``.
        """
        scaled = np.asarray(normalized, dtype=np.float64) * self.quantile
        return 0.5 * scaled * scaled

    def _smooth_exponential_integral(self, normalized: Float64Array) -> Float64Array:
        """
        ``E1(u) + log u``, the smooth part of the exponential integral, at ``u(s)``.

        Parameters
        ----------
        normalized : Float64Array
            Non-negative normalised residuals of any shape.

        Returns
        -------
        Float64Array
            ``E1(u) + log u``, ``-gamma`` at zero residual.
        """
        squares = self._normalized_square(normalized)
        values = np.full_like(squares, -EULER_GAMMA)
        is_positive = squares > 0.0
        positive = squares[is_positive]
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

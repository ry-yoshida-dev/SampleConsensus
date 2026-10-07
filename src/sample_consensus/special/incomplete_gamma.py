from __future__ import annotations

import math

import numpy as np

from ..type_alias import BoolArray, Float64Array

RELATIVE_TOLERANCE = 1e-15
SMALLEST_DENOMINATOR = 1e-300
MAXIMUM_TERM_COUNT = 1000


class IncompleteGamma:
    """
    Vectorised incomplete gamma functions for a positive order.

    MAGSAC++ needs both incomplete gamma functions, and NumPy ships neither. Rather than
    depend on SciPy for two functions, this class evaluates them the way Numerical
    Recipes does: the power series of the lower function where ``x < a + 1``, and the
    Legendre continued fraction of the upper function, evaluated by the modified Lentz
    method, elsewhere. Each converges fast in its own region, and the complementary
    function is obtained by subtracting from ``Gamma(a)``, which loses nothing because
    the subtracted part is the smaller of the two.

    Both functions are the non-regularised ones, so ``lower + upper == Gamma(a)``.
    """

    @staticmethod
    def lower(order: float, values: Float64Array) -> Float64Array:
        """
        Lower incomplete gamma function ``gamma(a, x)``.

        Parameters
        ----------
        order : float
            Order ``a``, strictly positive.
        values : Float64Array
            Arguments ``x``, non-negative, of any shape. ``inf`` is accepted.

        Returns
        -------
        Float64Array
            ``gamma(a, x)`` with the shape of ``values``.

        Raises
        ------
        ValueError
            If ``order`` is not positive or any value is negative or ``nan``.
        """
        arguments = IncompleteGamma._validated(order, values)
        is_series = arguments < order + 1.0
        result = np.empty_like(arguments)
        result[is_series] = IncompleteGamma._series(order, arguments[is_series])
        result[~is_series] = math.gamma(order) - IncompleteGamma._continued_fraction(
            order, arguments[~is_series]
        )
        return result

    @staticmethod
    def upper(order: float, values: Float64Array) -> Float64Array:
        """
        Upper incomplete gamma function ``Gamma(a, x)``.

        Parameters
        ----------
        order : float
            Order ``a``, strictly positive.
        values : Float64Array
            Arguments ``x``, non-negative, of any shape. ``inf`` is accepted.

        Returns
        -------
        Float64Array
            ``Gamma(a, x)`` with the shape of ``values``.

        Raises
        ------
        ValueError
            If ``order`` is not positive or any value is negative or ``nan``.
        """
        arguments = IncompleteGamma._validated(order, values)
        is_series = arguments < order + 1.0
        result = np.empty_like(arguments)
        result[is_series] = math.gamma(order) - IncompleteGamma._series(order, arguments[is_series])
        result[~is_series] = IncompleteGamma._continued_fraction(order, arguments[~is_series])
        return result

    @staticmethod
    def regularized_lower(order: float, values: Float64Array) -> Float64Array:
        """
        Regularised lower incomplete gamma function ``P(a, x)``.

        Parameters
        ----------
        order : float
            Order ``a``, strictly positive.
        values : Float64Array
            Arguments ``x``, non-negative, of any shape.

        Returns
        -------
        Float64Array
            ``gamma(a, x) / Gamma(a)``, in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``order`` is not positive or any value is negative or ``nan``.
        """
        return IncompleteGamma.lower(order, values) / math.gamma(order)

    @staticmethod
    def _validated(order: float, values: Float64Array) -> Float64Array:
        """
        Check the order and the arguments.

        Parameters
        ----------
        order : float
            Order ``a``.
        values : Float64Array
            Arguments ``x``.

        Returns
        -------
        Float64Array
            Arguments as a ``float64`` array.

        Raises
        ------
        ValueError
            If ``order`` is not a positive finite number or any value is negative or
            ``nan``.
        """
        if not (math.isfinite(order) and order > 0.0):
            raise ValueError(f"order must be positive and finite, got {order}")
        arguments = np.asarray(values, dtype=np.float64)
        is_invalid: BoolArray = np.isnan(arguments) | (arguments < 0.0)
        if bool(np.any(is_invalid)):
            raise ValueError("incomplete gamma arguments must be non-negative numbers")
        return arguments

    @staticmethod
    def _series(order: float, arguments: Float64Array) -> Float64Array:
        """
        Lower function from its power series, accurate for ``x < a + 1``.

        Parameters
        ----------
        order : float
            Order ``a``.
        arguments : Float64Array
            Arguments ``x``, all below ``a + 1``.

        Returns
        -------
        Float64Array
            ``gamma(a, x)``.

        Raises
        ------
        RuntimeError
            If the series failed to converge, which cannot happen in its region.
        """
        if arguments.size == 0:
            return arguments.copy()
        term = np.full_like(arguments, 1.0 / order)
        total = term.copy()
        denominator = order
        for _ in range(MAXIMUM_TERM_COUNT):
            denominator += 1.0
            term = term * arguments / denominator
            total = total + term
            if bool(np.all(np.abs(term) <= np.abs(total) * RELATIVE_TOLERANCE)):
                return total * IncompleteGamma._prefactor(order, arguments)
        raise RuntimeError(f"incomplete gamma series failed to converge for order {order}")

    @staticmethod
    def _continued_fraction(order: float, arguments: Float64Array) -> Float64Array:
        """
        Upper function from its continued fraction, accurate for ``x >= a + 1``.

        Parameters
        ----------
        order : float
            Order ``a``.
        arguments : Float64Array
            Arguments ``x``, all at least ``a + 1``. ``inf`` maps to zero.

        Returns
        -------
        Float64Array
            ``Gamma(a, x)``.

        Raises
        ------
        RuntimeError
            If the fraction failed to converge, which cannot happen in its region.
        """
        result = np.zeros_like(arguments)
        is_finite = np.isfinite(arguments)
        finite = arguments[is_finite]
        if finite.size == 0:
            return result
        denominator_term = finite + 1.0 - order
        lentz_c = np.full_like(finite, 1.0 / SMALLEST_DENOMINATOR)
        lentz_d = 1.0 / denominator_term
        fraction = lentz_d.copy()
        for index in range(1, MAXIMUM_TERM_COUNT + 1):
            numerator_term = -index * (index - order)
            denominator_term = denominator_term + 2.0
            lentz_d = numerator_term * lentz_d + denominator_term
            lentz_d = np.where(
                np.abs(lentz_d) < SMALLEST_DENOMINATOR, SMALLEST_DENOMINATOR, lentz_d
            )
            lentz_c = denominator_term + numerator_term / lentz_c
            lentz_c = np.where(
                np.abs(lentz_c) < SMALLEST_DENOMINATOR, SMALLEST_DENOMINATOR, lentz_c
            )
            lentz_d = 1.0 / lentz_d
            step = lentz_d * lentz_c
            fraction = fraction * step
            if bool(np.all(np.abs(step - 1.0) <= RELATIVE_TOLERANCE)):
                result[is_finite] = fraction * IncompleteGamma._prefactor(order, finite)
                return result
        raise RuntimeError(
            f"incomplete gamma continued fraction failed to converge for order {order}"
        )

    @staticmethod
    def _prefactor(order: float, arguments: Float64Array) -> Float64Array:
        """
        Common factor ``x^a exp(-x)``, evaluated in log space.

        Parameters
        ----------
        order : float
            Order ``a``.
        arguments : Float64Array
            Arguments ``x``.

        Returns
        -------
        Float64Array
            ``x^a exp(-x)``, with ``0`` at ``x = 0``.
        """
        with np.errstate(divide="ignore"):
            return np.exp(order * np.log(arguments) - arguments)

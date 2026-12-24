from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from sample_consensus import BoolArray, Float64Array, Solver


@dataclass(frozen=True)
class LineSolver(Solver[Float64Array, Float64Array]):
    """
    Computes lines in the plane, the concrete solver the runner is tested with.

    Models are coefficients ``(a, b, c)`` of ``a x + b y + c = 0`` with a unit normal.
    """

    @property
    @override
    def sample_size(self) -> int:
        """
        Two points determine a line.

        Returns
        -------
        int
            Two.
        """
        return 2

    @property
    @override
    def data_dimension(self) -> int:
        """
        One row is one point.

        Returns
        -------
        int
            Two.
        """
        return 2

    @override
    def to_rows(self, data: Float64Array) -> Float64Array:
        """
        Validate the points.

        Parameters
        ----------
        data : Float64Array
            Positions with shape ``(N, 2)``.

        Returns
        -------
        Float64Array
            The positions as a contiguous ``float64`` array.

        Raises
        ------
        ValueError
            If the points are not ``(N, 2)`` or hold non-finite values.
        """
        rows = np.ascontiguousarray(data, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {rows.shape}")
        if not bool(np.all(np.isfinite(rows))):
            raise ValueError("points must hold finite coordinates")
        return rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """
        Reject pairs of coincident points.

        Parameters
        ----------
        samples : Float64Array
            Point pairs with shape ``(B, 2, 2)``.

        Returns
        -------
        BoolArray
            ``True`` where the two points differ.
        """
        return np.any(samples[:, 1] != samples[:, 0], axis=1)

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Line through each pair of points.

        Parameters
        ----------
        samples : Float64Array
            Point pairs with shape ``(B, 2, 2)``, already screened.

        Returns
        -------
        Float64Array
            Coefficients with shape ``(B, 3)``.
        """
        direction = samples[:, 1] - samples[:, 0]
        normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
        normal /= np.hypot(normal[:, 0], normal[:, 1])[:, np.newaxis]
        offset = -np.sum(normal * samples[:, 0], axis=1)
        return np.column_stack([normal, offset])

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Weighted total least squares line, in closed form.

        Parameters
        ----------
        rows : Float64Array
            Positions with shape ``(N, 2)``.
        weights : Float64Array
            Non-negative weights with shape ``(N,)``.
        initial : Float64Array | None
            Current best line. Unused by the closed form.

        Returns
        -------
        Float64Array | None
            Coefficients with shape ``(3,)``, or ``None`` when the weighted points do
            not span a direction.
        """
        total = float(np.sum(weights))
        if total <= 0.0:
            return None
        centroid = weights @ rows / total
        offsets = rows - centroid
        eigenvalues, eigenvectors = np.linalg.eigh((offsets * weights[:, np.newaxis]).T @ offsets)
        if eigenvalues[1] <= 0.0:
            return None
        normal = eigenvectors[:, 0]
        return np.array([normal[0], normal[1], -float(normal @ centroid)])

    @override
    def to_model(self, parameters: Float64Array) -> Float64Array:
        """
        Coefficients with a fixed sign, so that equal lines compare equal.

        Parameters
        ----------
        parameters : Float64Array
            Coefficients with shape ``(3,)``.

        Returns
        -------
        Float64Array
            Coefficients whose first non-zero normal component is positive.
        """
        sign = (
            1.0 if parameters[0] > 0.0 or (parameters[0] == 0.0 and parameters[1] > 0.0) else -1.0
        )
        coefficients: Float64Array = sign * parameters
        return coefficients

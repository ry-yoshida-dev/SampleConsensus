"""``ConsensusResult``, the model, inlier mask and residuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray


@dataclass(frozen=True, eq=False)
class ConsensusResult[ModelT]:
    """
    Outcome of a sample consensus run.

    Attributes
    ----------
    model : ModelT
        Best model found, after refinement.
    is_inlier : BoolArray
        Mask with shape ``(N,)``, aligned with the input rows, ``True`` for the rows
        the model accepts.
    residuals : Float64Array
        Residual of every row under ``model``, shape ``(N,)``.
    loss : float
        Evaluator loss of ``model``. RANSAC, MSAC and MAGSAC++ all
        express it as an effective number of outliers; LMedS as the median squared
        residual.
    iteration_count : int
        Number of minimal samples drawn.
    """

    model: ModelT
    is_inlier: BoolArray
    residuals: Float64Array
    loss: float
    iteration_count: int

    def __post_init__(self) -> None:
        """Validate the fields and derive the rest."""
        is_inlier = np.ascontiguousarray(self.is_inlier, dtype=np.bool_).reshape(-1)
        residuals = np.ascontiguousarray(self.residuals, dtype=np.float64).reshape(-1)
        if is_inlier.shape != residuals.shape:
            raise ValueError(
                f"is_inlier and residuals must align, got {is_inlier.shape} and {residuals.shape}"
            )
        object.__setattr__(self, "is_inlier", is_inlier)
        object.__setattr__(self, "residuals", residuals)

    @property
    def inlier_count(self) -> int:
        """
        Number of accepted rows.

        Returns
        -------
        int
            Count of ``True`` entries in ``is_inlier``.
        """
        return int(np.count_nonzero(self.is_inlier))

    @property
    def inlier_ratio(self) -> float:
        """
        Fraction of rows the model accepts.

        Returns
        -------
        float
            Value in ``[0, 1]``.
        """
        return self.inlier_count / int(self.is_inlier.shape[0])

    @property
    def inlier_indices(self) -> IndexArray:
        """
        Row indices of the inliers, ascending.

        Returns
        -------
        IndexArray
            Array with shape ``(inlier_count,)``.
        """
        return np.flatnonzero(self.is_inlier)

    @override
    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Model type, inlier count, ratio and iterations.
        """
        return (
            f"ConsensusResult(model={type(self.model).__name__}, "
            + f"inliers={self.inlier_count}/{self.is_inlier.shape[0]}, "
            + f"ratio={self.inlier_ratio:.3f}, iterations={self.iteration_count})"
        )

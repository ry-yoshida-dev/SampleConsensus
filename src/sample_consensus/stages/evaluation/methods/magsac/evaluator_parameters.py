"""``MagsacEvaluatorParameters``, the configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

from ...evaluator_parameters import EvaluatorParameters
from ...method import EvaluatorMethod
from ...model_evaluator import ModelEvaluator
from ...threshold_validator import ThresholdValidator
from .threshold_evaluator import MagsacEvaluator

DEFAULT_MARGINALIZATION_FACTOR = 3.0


@dataclass(frozen=True)
class MagsacEvaluatorParameters(EvaluatorParameters, method=EvaluatorMethod.MAGSAC_PLUS_PLUS):
    """
    MAGSAC++ (Barath, Noskova, Ivashechkin and Matas, 2020).

    Instead of committing to one noise scale, the loss is marginalised over every scale
    up to ``sigma_max = maximum_threshold / k``, ``k`` being the 0.99 quantile of the
    residual's chi distribution. The result is a smooth, redescending M-estimator whose
    IRLS weights (sigma-consensus++) drive local optimisation and the final re-fit.

    Two thresholds play two roles. ``threshold`` classifies rows into inliers and
    outliers, exactly as it does for :class:`RansacEvaluatorParameters` and
    :class:`MsacEvaluatorParameters`, so the evaluators are interchangeable. The
    marginalisation range ``maximum_threshold = marginalization_factor * threshold``
    should be generous: when the true noise exceeds ``sigma_max`` the weights reject
    genuine inliers and the fit degrades, while a range that is too wide costs little, so
    the default factor is three.

    The residual's degrees of freedom ``nu`` come from the residual calculator: the
    codimension of the model in the space the residual measures, such as one for a
    point-to-line or Sampson distance and two for a reprojection error. The reference
    implementation uses the dimension of a data row instead, four for a point
    correspondence, which overstates ``nu`` for a Sampson distance and so places
    ``sigma_max`` too low.

    Attributes
    ----------
    threshold : float
        Largest residual of an inlier, in the data's units.
    marginalization_factor : float
        Ratio of the marginalisation range to ``threshold``, at least one.
    """

    threshold: float
    marginalization_factor: float = DEFAULT_MARGINALIZATION_FACTOR

    def __post_init__(self) -> None:
        """Validate the fields."""
        ThresholdValidator.validate(self.threshold)
        if not (math.isfinite(self.marginalization_factor) and self.marginalization_factor >= 1.0):
            raise ValueError(
                "marginalization_factor must be a finite number of at least 1, got "
                + f"{self.marginalization_factor}"
            )

    @property
    def maximum_threshold(self) -> float:
        """
        Largest residual that still carries weight.

        Returns
        -------
        float
            ``marginalization_factor * threshold``.
        """
        return self.marginalization_factor * self.threshold

    @override
    def bind(self, sample_size: int, degrees_of_freedom: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample. Unused.
        degrees_of_freedom : int
            Degrees of freedom of the residual, ``nu`` of its chi distribution.

        Returns
        -------
        ModelEvaluator
            Marginalising evaluator, its tables rescaled from the kernel shared per
            ``degrees_of_freedom`` in microseconds.

        Raises
        ------
        ValueError
            If ``degrees_of_freedom`` is below one.
        """
        return MagsacEvaluator(
            threshold=self.threshold,
            maximum_threshold=self.maximum_threshold,
            degrees_of_freedom=degrees_of_freedom,
        )

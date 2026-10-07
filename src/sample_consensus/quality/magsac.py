from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

from .evaluator_config import EvaluatorConfig
from .magsac_evaluator import MagsacEvaluator
from .model_evaluator import ModelEvaluator
from .threshold import Threshold

DEFAULT_MARGINALIZATION_FACTOR = 3.0


@dataclass(frozen=True)
class MagsacEvaluatorConfig(EvaluatorConfig):
    """
    MAGSAC++ (Barath, Noskova, Ivashechkin and Matas, 2020).

    Instead of committing to one noise scale, the loss is marginalised over every scale
    up to ``sigma_max = maximum_threshold / k``, ``k`` being the 0.99 quantile of the
    residual's chi distribution. The result is a smooth, redescending M-estimator whose
    IRLS weights (sigma-consensus++) drive local optimisation and the final re-fit.

    Two thresholds play two roles. ``threshold`` classifies rows into inliers and
    outliers, exactly as it does for :class:`RansacEvaluatorConfig` and
    :class:`MsacEvaluatorConfig`, so the evaluators are interchangeable. The
    marginalisation range ``maximum_threshold = marginalization_factor * threshold``
    should be generous: when the true noise exceeds ``sigma_max`` the weights reject
    genuine inliers and the fit degrades, while a range that is too wide costs little, so
    the default factor is three.

    As in the reference implementation, the residual's degrees of freedom are taken to
    be the dimension of one data row.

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
        Threshold.validate(self.threshold)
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
    def bind(self, sample_size: int, data_dimension: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample. Unused.
        data_dimension : int
            Number of columns in one data row, used as the residual's degrees of
            freedom.

        Returns
        -------
        ModelEvaluator
            Marginalising evaluator with its loss table built.

        Raises
        ------
        ValueError
            If ``data_dimension`` is below two.
        """
        return MagsacEvaluator(
            threshold=self.threshold,
            maximum_threshold=self.maximum_threshold,
            degrees_of_freedom=data_dimension,
        )

"""``MsacEvaluatorParameters``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from ...evaluator_parameters import EvaluatorParameters
from ...method import EvaluatorMethod
from ...model_evaluator import ModelEvaluator
from ...threshold_validator import ThresholdValidator
from .threshold_evaluator import MsacEvaluator


@dataclass(frozen=True)
class MsacEvaluatorParameters(EvaluatorParameters, method=EvaluatorMethod.MSAC):
    """
    M-estimator sample consensus (Torr and Zisserman, 2000).

    Inliers cost their squared residual and outliers a constant, so among models with
    the same support the tighter fit wins. The loss is divided by ``t^2``, which
    makes it read as an effective outlier count, comparable with RANSAC's.

    Attributes
    ----------
    threshold : float
        Largest residual an inlier may have, in the data's units.
    """

    threshold: float

    def __post_init__(self) -> None:
        """Validate the fields."""
        ThresholdValidator.validate(self.threshold)

    @override
    def bind(self, sample_size: int, degrees_of_freedom: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample. Unused.
        degrees_of_freedom : int
            Degrees of freedom of the residual. Unused.

        Returns
        -------
        ModelEvaluator
            Truncated-quadratic evaluator.
        """
        return MsacEvaluator(threshold=self.threshold)

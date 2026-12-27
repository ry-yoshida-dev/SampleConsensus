"""``RansacEvaluatorParameters``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from ...evaluator_parameters import EvaluatorParameters
from ...method import EvaluatorMethod
from ...model_evaluator import ModelEvaluator
from ...threshold_validator import ThresholdValidator
from .threshold_evaluator import RansacEvaluator


@dataclass(frozen=True)
class RansacEvaluatorParameters(EvaluatorParameters, method=EvaluatorMethod.RANSAC):
    """
    Classic RANSAC: rank models by their number of inliers.

    Every inlier counts the same however well it fits, so two models with equal
    support are indistinguishable. :class:`MsacEvaluatorParameters` breaks that tie at no extra cost
    and is usually the better default among the threshold-based rules.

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
            Inlier-counting evaluator.
        """
        return RansacEvaluator(threshold=self.threshold)

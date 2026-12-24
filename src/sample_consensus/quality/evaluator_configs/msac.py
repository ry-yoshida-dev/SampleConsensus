from __future__ import annotations

from dataclasses import dataclass
from typing import override

from ..evaluator_config import EvaluatorConfig
from ..model_evaluator import ModelEvaluator
from ..threshold import Threshold
from ..threshold_evaluators.msac import MsacEvaluator


@dataclass(frozen=True)
class MsacEvaluatorConfig(EvaluatorConfig):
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
        Threshold.validate(self.threshold)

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

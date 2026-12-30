"""``LmedsEvaluatorParameters``, the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from ...evaluator_parameters import EvaluatorParameters
from ...method import EvaluatorMethod
from ...model_evaluator import ModelEvaluator
from .model_evaluator import LmedsEvaluator


@dataclass(frozen=True)
class LmedsEvaluatorParameters(EvaluatorParameters, method=EvaluatorMethod.LMEDS):
    """
    Least median of squares (Rousseeuw, 1984).

    Needs no threshold: the noise scale is estimated from the median residual of the
    winning model. The price is a breakdown point of one half — with more than 50 %
    outliers the median residual is an outlier's, and the fit goes wherever they agree.
    """

    @override
    def bind(self, sample_size: int, degrees_of_freedom: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample.
        degrees_of_freedom : int
            Degrees of freedom of the residual, which convert its median to a noise scale.

        Returns
        -------
        ModelEvaluator
            Least-median evaluator.
        """
        return LmedsEvaluator(sample_size=sample_size, degrees_of_freedom=degrees_of_freedom)

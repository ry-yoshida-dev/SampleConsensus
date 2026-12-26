"""M-estimator sample consensus: inliers cost their squared residual and outliers a constant."""

from .evaluator_parameters import MsacEvaluatorParameters
from .threshold_evaluator import MsacEvaluator

__all__ = ["MsacEvaluator", "MsacEvaluatorParameters"]

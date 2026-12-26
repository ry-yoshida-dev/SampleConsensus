"""What a model library supplies, and the per-run problem the stages share."""

from .candidate import Candidate
from .problem import FittingProblem
from .residual_calculator import ResidualCalculator
from .solver import Solver

__all__ = ["Candidate", "FittingProblem", "ResidualCalculator", "Solver"]

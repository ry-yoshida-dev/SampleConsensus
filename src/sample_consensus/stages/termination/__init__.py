"""When to stop drawing samples, accounting for good models that verification may have discarded."""

from .criterion import TerminationCriterion
from .rejection_history import RejectionHistory

__all__ = ["RejectionHistory", "TerminationCriterion"]

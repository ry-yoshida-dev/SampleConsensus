"""Exact verification: every hypothesis is evaluated against every row in stacked NumPy blocks."""

from .verification_run import ExhaustiveVerificationRun
from .verifier import ExhaustiveVerifier

__all__ = ["ExhaustiveVerificationRun", "ExhaustiveVerifier"]

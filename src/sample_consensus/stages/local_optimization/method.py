"""``LocalOptimizerMethod``, the choice of local optimizer."""

from __future__ import annotations

from enum import Enum


class LocalOptimizerMethod(Enum):
    """
    How a model is improved by fitting it to more than a minimal sample.

    Each member names its local optimizer in a config section;
    :meth:`LocalOptimizer.build_default` builds its defaults.

    Attributes
    ----------
    LO_PLUS : LocalOptimizerMethod
        LO+ (Lebeda, Matas and Chum, 2012): an inner RANSAC on non-minimal samples, then
        iterative least squares with a shrinking threshold.
    ITERATIVE_REFIT : LocalOptimizerMethod
        Re-fitting to the evaluator's weights while the loss decreases.
    """

    LO_PLUS = "lo_plus"
    ITERATIVE_REFIT = "iterative_refit"

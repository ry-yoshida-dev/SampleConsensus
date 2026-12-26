"""``VerifierMethod``, the choice of verifier."""

from __future__ import annotations

from enum import Enum


class VerifierMethod(Enum):
    """
    How hypotheses are checked against the data rows.

    Each member names its verifier in a config section; :meth:`Verifier.build_default`
    builds its defaults.

    Attributes
    ----------
    SPRT : VerifierMethod
        Wald's sequential probability ratio test with exact loss pruning: bad
        hypotheses are rejected after a few dozen rows. The fastest on large data.
    EXHAUSTIVE : VerifierMethod
        Every hypothesis against every row. Exact, and the fastest on small data.
    """

    SPRT = "sprt"
    EXHAUSTIVE = "exhaustive"

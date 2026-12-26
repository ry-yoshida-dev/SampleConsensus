"""``ProsacTermination``, when PROSAC has drawn enough samples."""

from __future__ import annotations

from enum import Enum


class ProsacTermination(Enum):
    """
    When PROSAC has drawn enough samples.

    Attributes
    ----------
    FULL_SET : ProsacTermination
        RANSAC's bound over every row: the run ends once the samples drawn so far
        would have found an all-inlier sample of the best model among all ``N`` rows
        at the confidence. The pool keeps growing on its schedule and is never fixed,
        so the ranking only decides which samples come first, as in COLMAP's
        progressive sampler. The default: no pool of top-ranked rows can end the run on
        a model that is only locally supported, so a ranking that carries no
        information costs no accuracy, while a good ranking still finds the model in
        the first samples.
    NON_RANDOM_POOL : ProsacTermination
        Chum and Matas (2005): the run ends at the pool ``n*`` of top-ranked rows with
        the fewest samples still missing, among the pools whose support a wrong model
        would reach only by chance (*non-randomness*), counting only the samples that
        lie in that pool (*maximality*). Far fewer samples when the ranking correlates
        with correctness, but it only guarantees that no better model exists within
        ``n*``: a model supported by the top rows alone, such as one fitted to a
        near-degenerate part of the data or found under an uninformative ranking, can
        end the run while a better one exists among all rows.
    """

    FULL_SET = "full_set"
    NON_RANDOM_POOL = "non_random_pool"

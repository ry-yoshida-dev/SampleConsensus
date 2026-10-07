from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RefinementParameters:
    """
    How much weighted re-fitting to do around the best hypotheses.

    A model fitted to a minimal sample inherits all of that sample's noise. Re-fitting
    it to every row, weighted by the evaluator — inliers alone for RANSAC, MSAC and LMedS,
    sigma-consensus++ weights for MAGSAC++ — and repeating while the loss improves
    recovers most of the accuracy a perfect inlier set would give. Running it whenever
    the best model changes (LO-RANSAC, Chum, Matas and Kittler, 2003) also raises the
    inlier count the termination criterion sees, so sampling stops sooner.

    Attributes
    ----------
    local_iterations : int
        Maximum re-fits each time a new best model is found. Zero disables local
        optimisation.
    final_iterations : int
        Maximum re-fits of the winning model after sampling ends. Zero returns it as
        found.
    """

    local_iterations: int = 5
    final_iterations: int = 10

    def __post_init__(self) -> None:
        if self.local_iterations < 0:
            raise ValueError(f"local_iterations must be non-negative, got {self.local_iterations}")
        if self.final_iterations < 0:
            raise ValueError(f"final_iterations must be non-negative, got {self.final_iterations}")

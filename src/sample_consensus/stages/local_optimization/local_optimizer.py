from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ...fitting.candidate import Candidate
from ...fitting.problem import FittingProblem


class LocalOptimizer(ABC):
    """
    Strategy for improving a model by fitting it to more than a minimal sample.

    A model fitted to a minimal sample inherits all of that sample's noise. Re-fitting
    it to the rows the evaluator weights — inliers alone for RANSAC, MSAC and LMedS,
    sigma-consensus++ weights for MAGSAC++ — recovers most of the accuracy a perfect
    inlier set would give. Running it whenever the best model changes (LO-RANSAC, Chum,
    Matas and Kittler, 2003) also raises the inlier count the termination criterion
    sees, so sampling stops sooner.
    """

    @abstractmethod
    def optimize[DataT, ModelT](
        self,
        candidate: Candidate,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> Candidate:
        """
        Improve a model.

        Parameters
        ----------
        candidate : Candidate
            Model to start from, evaluated against every row.
        problem : FittingProblem[DataT, ModelT]
            Rows, solver, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of randomness for optimisers that sample.

        Returns
        -------
        Candidate
            A model whose loss is not higher than ``candidate``'s.
        """

"""``LocalOptimizer``, the strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from dataclass_initializer import DataclassInitializer

from ...fitting.candidate import Candidate
from ...fitting.problem import FittingProblem
from .method import LocalOptimizerMethod


class LocalOptimizer(ABC):
    """
    Strategy for improving a model by fitting it to more than a minimal sample.

    A model fitted to a minimal sample inherits all of that sample's noise. Re-fitting
    it to the rows the evaluator weights — inliers alone for RANSAC, MSAC and LMedS,
    sigma-consensus++ weights for MAGSAC++ — recovers most of the accuracy a perfect
    inlier set would give. Running it whenever the best model changes (LO-RANSAC, Chum,
    Matas and Kittler, 2003) also raises the inlier count the termination criterion
    sees, so sampling stops sooner.

    Each concrete subclass of the package names its method in the class statement,
    such as ``class LoPlusLocalOptimizer(LocalOptimizer, method=LocalOptimizerMethod.LO_PLUS)``,
    which registers it so that the method's type can be looked up and built from a
    config section. Subclasses defined elsewhere name none and are passed to the runner
    directly.

    Attributes
    ----------
    method : LocalOptimizerMethod
        The method a registered subclass implements.
    """

    method: ClassVar[LocalOptimizerMethod]
    _types: ClassVar[dict[LocalOptimizerMethod, type[LocalOptimizer]]] = {}

    def __init_subclass__(cls, *, method: LocalOptimizerMethod | None = None) -> None:
        """Register the subclass under its method, if it names one."""
        super().__init_subclass__()
        if method is None:
            return
        if method in LocalOptimizer._types:
            raise TypeError(f"{method.value} already has a local optimizer")
        cls.method = method
        LocalOptimizer._types[method] = cls

    @staticmethod
    def type_of(method: LocalOptimizerMethod) -> type[LocalOptimizer]:
        """
        Get the registered type of a method.

        Parameters
        ----------
        method : LocalOptimizerMethod
            The method.

        Returns
        -------
        type[LocalOptimizer]
            The registered type.
        """
        return LocalOptimizer._types[method]

    @staticmethod
    def build_default(method: LocalOptimizerMethod) -> LocalOptimizer:
        """
        Build the default configuration of a method.

        Parameters
        ----------
        method : LocalOptimizerMethod
            The local optimisation strategy.

        Returns
        -------
        LocalOptimizer
            The local optimizer, to pass to `SACRunner` as ``local_optimizer`` or
            ``final_optimizer``.
        """
        return DataclassInitializer.build(LocalOptimizer.type_of(method), {})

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

"""``Verifier``, the configuration interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from dataclass_initializer import DataclassInitializer

from ...fitting.problem import FittingProblem
from .method import VerifierMethod
from .verification_run import VerificationRun


class Verifier(ABC):
    """
    Strategy for checking hypotheses against the data rows.

    Verification dominates the cost of a run on large data: every hypothesis meets every
    row unless the verifier can tell early that it will not win. Implementations trade
    exactness for that speed, and report what they trade through
    :meth:`VerificationRun.rejection_history`, which termination accounts for.

    Each concrete subclass of the package names its method in the class statement,
    such as ``class SprtVerifier(Verifier, method=VerifierMethod.SPRT)``,
    which registers it so that the method's type can be looked up and built from a
    config section. Subclasses defined elsewhere name none and are passed to the runner
    directly.

    Attributes
    ----------
    method : VerifierMethod
        The method a registered subclass implements.
    """

    method: ClassVar[VerifierMethod]
    _types: ClassVar[dict[VerifierMethod, type[Verifier]]] = {}

    def __init_subclass__(cls, *, method: VerifierMethod | None = None) -> None:
        """Register the subclass under its method, if it names one."""
        super().__init_subclass__()
        if method is None:
            return
        if method in Verifier._types:
            raise TypeError(f"{method.value} already has a verifier")
        cls.method = method
        Verifier._types[method] = cls

    @staticmethod
    def type_of(method: VerifierMethod) -> type[Verifier]:
        """
        Get the registered type of a method.

        Parameters
        ----------
        method : VerifierMethod
            The method.

        Returns
        -------
        type[Verifier]
            The registered type.
        """
        return Verifier._types[method]

    @staticmethod
    def build_default(method: VerifierMethod) -> Verifier:
        """
        Build the default configuration of a method.

        Parameters
        ----------
        method : VerifierMethod
            The verification strategy.

        Returns
        -------
        Verifier
            The verifier, to pass to `SACRunner` as ``verifier``.
        """
        return DataclassInitializer.build(Verifier.type_of(method), {})

    @abstractmethod
    def start[DataT, ModelT](
        self,
        problem: FittingProblem[DataT, ModelT],
        generator: np.random.Generator,
    ) -> VerificationRun:
        """
        Begin verification for one estimation run.

        Parameters
        ----------
        problem : FittingProblem[DataT, ModelT]
            Rows, residual calculator and evaluator of the run.
        generator : np.random.Generator
            Source of randomness, for instance for the order rows are visited in.

        Returns
        -------
        VerificationRun
            The run's verification state.
        """

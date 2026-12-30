"""``EvaluatorParameters``, the solver-independent configuration interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from dataclass_initializer import DataclassInitializer

from .method import EvaluatorMethod
from .model_evaluator import ModelEvaluator


class EvaluatorParameters(ABC):
    """
    Configuration of a model evaluator, independent of any solver.

    Some evaluators depend on the model: MAGSAC++ on the residual's degrees of freedom,
    LMedS on them and on the minimal sample size. :meth:`bind` supplies those once, and
    returns the :class:`ModelEvaluator` the estimation loop calls.

    Each concrete subclass of the package names its method in the class statement,
    such as ``class MsacEvaluatorParameters(EvaluatorParameters, method=EvaluatorMethod.MSAC)``,
    which registers it so that the method's type can be looked up and built from a
    config section. Subclasses defined elsewhere name none and are passed to the runner
    directly.

    Attributes
    ----------
    method : EvaluatorMethod
        The method a registered subclass implements.
    """

    method: ClassVar[EvaluatorMethod]
    _types: ClassVar[dict[EvaluatorMethod, type[EvaluatorParameters]]] = {}

    def __init_subclass__(cls, *, method: EvaluatorMethod | None = None) -> None:
        """Register the subclass under its method, if it names one."""
        super().__init_subclass__()
        if method is None:
            return
        if method in EvaluatorParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        EvaluatorParameters._types[method] = cls

    @staticmethod
    def type_of(method: EvaluatorMethod) -> type[EvaluatorParameters]:
        """
        Get the registered type of a method.

        Parameters
        ----------
        method : EvaluatorMethod
            The method.

        Returns
        -------
        type[EvaluatorParameters]
            The registered type.
        """
        return EvaluatorParameters._types[method]

    @staticmethod
    def build_default(method: EvaluatorMethod, threshold: float) -> EvaluatorParameters:
        """
        Build the default configuration of a method.

        Parameters
        ----------
        method : EvaluatorMethod
            The rule.
        threshold : float
            Largest residual of an inlier, in the units of the residual calculator;
            ignored by LMedS.

        Returns
        -------
        EvaluatorParameters
            The parameters, to pass to `SACRunner` as ``evaluator``.

        Raises
        ------
        ValueError
            If the rule uses the threshold and it is not positive and finite.
        """
        values: dict[str, object] = {}
        if method.is_threshold_used:
            values["threshold"] = float(threshold)
        return DataclassInitializer.build(EvaluatorParameters.type_of(method), values)

    @abstractmethod
    def bind(self, sample_size: int, degrees_of_freedom: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver and residual calculator.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample, from
            :attr:`~sample_consensus.Solver.sample_size`.
        degrees_of_freedom : int
            Degrees of freedom of the residual, from
            :attr:`~sample_consensus.ResidualCalculator.degrees_of_freedom`.

        Returns
        -------
        ModelEvaluator
            Evaluator for those residuals.
        """

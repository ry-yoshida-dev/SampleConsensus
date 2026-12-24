from __future__ import annotations

from abc import ABC, abstractmethod

from .model_evaluator import ModelEvaluator


class EvaluatorConfig(ABC):
    """
    Configuration of a model evaluator, independent of any solver.

    Some evaluators depend on the model: MAGSAC++ on the residual's degrees of freedom,
    LMedS on the minimal sample size. :meth:`bind` supplies those once, and
    returns the :class:`ModelEvaluator` the estimation loop calls.
    """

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

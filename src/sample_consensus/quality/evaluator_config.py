from __future__ import annotations

from abc import ABC, abstractmethod

from .model_evaluator import ModelEvaluator


class EvaluatorConfig(ABC):
    """
    Configuration of a model evaluator, independent of any solver.

    Some evaluators depend on the solver: MAGSAC++ on the dimension of a data row,
    LMedS on the minimal sample size. :meth:`bind` supplies those once, and
    returns the :class:`ModelEvaluator` the estimation loop calls.
    """

    @abstractmethod
    def bind(self, sample_size: int, data_dimension: int) -> ModelEvaluator:
        """
        Build the evaluator for a solver.

        Parameters
        ----------
        sample_size : int
            Number of rows in a minimal sample.
        data_dimension : int
            Number of columns in one data row.

        Returns
        -------
        ModelEvaluator
            Evaluator for residuals of that solver.
        """

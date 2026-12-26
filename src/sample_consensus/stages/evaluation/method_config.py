"""``EvaluatorMethodConfig``, a rule and its parameters as a config section writes them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..method_config import MethodConfig
from .evaluator_parameters import EvaluatorParameters
from .method import EvaluatorMethod


@dataclass(frozen=True, eq=False)
class EvaluatorMethodConfig(MethodConfig[EvaluatorParameters]):
    """
    An evaluator method and its parameters, as written in a config section.

    Builds from a section such as ``{method: magsac_plus_plus, parameters: {threshold: 1.5}}``.

    Attributes
    ----------
    method : EvaluatorMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their defaults.
    """

    method: EvaluatorMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    @override
    def parameters_type(self) -> type[EvaluatorParameters]:
        """
        Get the parameter dataclass type of the method.

        Returns
        -------
        type[EvaluatorParameters]
            The registered type of ``method``.
        """
        return EvaluatorParameters.type_of(self.method)

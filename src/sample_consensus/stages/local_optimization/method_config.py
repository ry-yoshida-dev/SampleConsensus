"""``LocalOptimizerMethodConfig``, a local optimizer and its parameters section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..method_config import MethodConfig
from .local_optimizer import LocalOptimizer
from .method import LocalOptimizerMethod


@dataclass(frozen=True, eq=False)
class LocalOptimizerMethodConfig(MethodConfig[LocalOptimizer]):
    """
    A local optimizer method and its parameters, as written in a config section.

    Builds from a section such as ``{method: iterative_refit, parameters: {iterations: 10}}``.

    Attributes
    ----------
    method : LocalOptimizerMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's local optimizer dataclass; missing fields take their defaults.
    """

    method: LocalOptimizerMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    @override
    def parameters_type(self) -> type[LocalOptimizer]:
        """
        Get the local optimizer dataclass type of the method.

        Returns
        -------
        type[LocalOptimizer]
            The registered type of ``method``.
        """
        return LocalOptimizer.type_of(self.method)

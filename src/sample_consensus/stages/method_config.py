"""``MethodConfig``, the base of each stage's method and parameters section."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import override

from dataclass_initializer import DataclassInitializer


class MethodConfig[ParametersT](ABC):
    """
    A stage's method and its parameters, as written in a config section.

    Concrete subclasses are frozen dataclasses with a ``method`` field, the stage's
    method enum written by value, and a ``parameters`` field, the fields of the
    method's parameter dataclass, so that a section such as
    ``{method: prosac, parameters: {growth_horizon: 100000}}`` builds them through
    DataclassInitializer or DictConfigHandler. Missing parameters take their defaults.
    The parameters are validated on construction, and two configs are equal when they
    build equal parameters.

    Attributes
    ----------
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass.
    """

    parameters: dict[str, object | None]

    def __post_init__(self) -> None:
        """Validate the parameters by building them."""
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return bool(self.build_parameters() == other.build_parameters())

    @abstractmethod
    def parameters_type(self) -> type[ParametersT]:
        """
        Get the parameter dataclass of the method.

        Returns
        -------
        type[ParametersT]
            The registered parameter type of ``method``.
        """

    def build_parameters(self) -> ParametersT:
        """
        Build the parameters of the method.

        Returns
        -------
        ParametersT
            The parameters.
        """
        return DataclassInitializer.build(self.parameters_type(), self.parameters)

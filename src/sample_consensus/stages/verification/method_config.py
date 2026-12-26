"""``VerifierMethodConfig``, a verifier and its parameters as a config section writes them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..method_config import MethodConfig
from .method import VerifierMethod
from .verifier import Verifier


@dataclass(frozen=True, eq=False)
class VerifierMethodConfig(MethodConfig[Verifier]):
    """
    A verifier method and its parameters, as written in a config section.

    Builds from a section such as ``{method: sprt, parameters: {model_cost: 200.0}}``.

    Attributes
    ----------
    method : VerifierMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's verifier dataclass; missing fields take their defaults.
    """

    method: VerifierMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    @override
    def parameters_type(self) -> type[Verifier]:
        """
        Get the verifier dataclass type of the method.

        Returns
        -------
        type[Verifier]
            The registered type of ``method``.
        """
        return Verifier.type_of(self.method)

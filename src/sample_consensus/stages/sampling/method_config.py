"""``SamplerMethodConfig``, a sampler and its parameters as a config section writes them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..method_config import MethodConfig
from .method import SamplerMethod
from .sampler import Sampler


@dataclass(frozen=True, eq=False)
class SamplerMethodConfig(MethodConfig[Sampler]):
    """
    A sampler method and its parameters, as written in a config section.

    Builds from a section such as ``{method: prosac, parameters: {growth_horizon: 100000}}``.

    Attributes
    ----------
    method : SamplerMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's sampler dataclass; missing fields take their defaults.
    """

    method: SamplerMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    @override
    def parameters_type(self) -> type[Sampler]:
        """
        Get the sampler dataclass type of the method.

        Returns
        -------
        type[Sampler]
            The registered type of ``method``.
        """
        return Sampler.type_of(self.method)

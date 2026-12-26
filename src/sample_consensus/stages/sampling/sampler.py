"""``Sampler``, the configuration interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from array_type import IndexArray
from dataclass_initializer import DataclassInitializer

from .method import SamplerMethod
from .sample_stream import SampleStream


class Sampler(ABC):
    """
    Strategy for choosing which data rows form each minimal sample.

    Each concrete subclass of the package names its method in the class statement,
    such as ``class UniformSampler(Sampler, method=SamplerMethod.UNIFORM)``,
    which registers it so that the method's type can be looked up and built from a
    config section. Subclasses defined elsewhere name none and are passed to the runner
    directly.

    Attributes
    ----------
    method : SamplerMethod
        The method a registered subclass implements.
    """

    method: ClassVar[SamplerMethod]
    _types: ClassVar[dict[SamplerMethod, type[Sampler]]] = {}

    def __init_subclass__(cls, *, method: SamplerMethod | None = None) -> None:
        """Register the subclass under its method, if it names one."""
        super().__init_subclass__()
        if method is None:
            return
        if method in Sampler._types:
            raise TypeError(f"{method.value} already has a sampler")
        cls.method = method
        Sampler._types[method] = cls

    @staticmethod
    def type_of(method: SamplerMethod) -> type[Sampler]:
        """
        Get the registered type of a method.

        Parameters
        ----------
        method : SamplerMethod
            The method.

        Returns
        -------
        type[Sampler]
            The registered type.
        """
        return Sampler._types[method]

    @staticmethod
    def build_default(method: SamplerMethod) -> Sampler:
        """
        Build the default configuration of a method.

        Parameters
        ----------
        method : SamplerMethod
            The sampling strategy.

        Returns
        -------
        Sampler
            The sampler, to pass to `SACRunner` as ``sampler``.
        """
        return DataclassInitializer.build(Sampler.type_of(method), {})

    @abstractmethod
    def start(
        self,
        ordering: IndexArray,
        sample_size: int,
        generator: np.random.Generator,
    ) -> SampleStream:
        """
        Begin sampling for one estimation run.

        Parameters
        ----------
        ordering : IndexArray
            Permutation of the row indices from the most to the least reliable, shape
            ``(N,)`` with ``N`` at least ``sample_size``. Samplers that ignore the
            ranking use only its length.
        sample_size : int
            Number of rows in each minimal sample.
        generator : np.random.Generator
            Source of randomness the stream draws from.

        Returns
        -------
        SampleStream
            Stream yielding batches of samples.

        Raises
        ------
        ValueError
            If there are fewer rows than a sample.
        """

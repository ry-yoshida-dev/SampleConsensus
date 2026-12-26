"""``Solver``, the interface computing model parameters from rows."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from array_type import BoolArray, Float64Array


class Solver[DataT, ModelT](ABC):
    """
    Computes the parameters of one kind of model from data rows.

    A solver turns the caller's data into a ``(N, D)`` block of rows, computes model
    parameters from minimal samples and from weighted rows (warm-started from the
    current best model when there is one), and converts the final
    parameters to the caller's model type. Its counterpart
    :class:`~sample_consensus.ResidualCalculator` measures how far each row lies from
    those parameters; the two must agree on the parameter layout.

    Every method that computes parameters works on a batch. Parameters carry a leading
    hypothesis axis — ``(K, 3)`` for ``K`` lines, ``(K, 3, 3)`` for ``K`` matrices — and
    only the winner is converted to ``ModelT`` by :meth:`to_model`.
    """

    @property
    @abstractmethod
    def sample_size(self) -> int:
        """
        Number of rows in a minimal sample.

        Returns
        -------
        int
            Smallest number of rows :meth:`solve_minimal` computes a model from.
        """

    @property
    @abstractmethod
    def data_dimension(self) -> int:
        """
        Number of columns in one data row.

        Returns
        -------
        int
            ``D`` in the ``(N, D)`` block :meth:`to_rows` returns.
        """

    @abstractmethod
    def to_rows(self, data: DataT) -> Float64Array:
        """
        Validate the caller's data and lay it out as rows.

        Parameters
        ----------
        data : DataT
            Data in the solver's own type.

        Returns
        -------
        Float64Array
            Block with shape ``(N, data_dimension)``, all finite.

        Raises
        ------
        ValueError
            If the data is misshapen or holds non-finite values.
        """

    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """
        Reject minimal samples that cannot produce a meaningful model.

        Screening is cheaper than solving, and a degenerate sample yields a model that
        is either undefined or wrong. The default accepts every sample.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples with shape ``(B, sample_size, data_dimension)``.

        Returns
        -------
        BoolArray
            ``True`` for the samples worth solving, shape ``(B,)``.
        """
        return np.ones(samples.shape[0], dtype=np.bool_)

    @abstractmethod
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Compute every model consistent with each minimal sample.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples with shape ``(B, sample_size, data_dimension)``.

        Returns
        -------
        Float64Array
            Model parameters with a leading hypothesis axis of length ``K``. ``K`` may
            differ from ``B``: a sample may have several solutions, or none.
        """

    @abstractmethod
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Compute one model from weighted rows by least squares.

        The estimation loop passes only rows with positive weight, so ``rows`` may be a
        subset of the data, as small as a non-minimal sample.

        Parameters
        ----------
        rows : Float64Array
            Data rows with shape ``(N, data_dimension)``.
        weights : Float64Array
            Positive weight per row, shape ``(N,)``.
        initial : Float64Array | None
            Parameters of the current best model, without the hypothesis axis, for an
            iterative solver to start from. The loop passes it during local optimisation
            and the final refinement; ``None`` means no estimate is available. A
            closed-form solver may ignore it.

        Returns
        -------
        Float64Array | None
            Parameters of one model, without the hypothesis axis, or ``None`` when the
            weighted rows do not determine a model.
        """

    @abstractmethod
    def to_model(self, parameters: Float64Array) -> ModelT:
        """
        Wrap the parameters of one model in its public type.

        Parameters
        ----------
        parameters : Float64Array
            Parameters of one model, without the hypothesis axis.

        Returns
        -------
        ModelT
            The model.
        """

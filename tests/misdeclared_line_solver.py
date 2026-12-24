from __future__ import annotations

from dataclasses import dataclass
from typing import override

from tests.line_solver import LineSolver


@dataclass(frozen=True)
class MisdeclaredLineSolver(LineSolver):
    """
    Line solver declaring a row width its rows do not have.
    """

    @property
    @override
    def data_dimension(self) -> int:
        """
        Three, although the rows hold two coordinates.

        Returns
        -------
        int
            Three.
        """
        return 3

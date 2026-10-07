from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type Float64Array = NDArray[np.float64]
type IndexArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]

__all__ = [
    "BoolArray",
    "Float64Array",
    "IndexArray",
]

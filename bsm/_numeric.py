from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]
Numeric: TypeAlias = float | FloatArray

__all__ = ["BoolArray", "FloatArray", "Numeric", "as_array", "scalarize"]


def as_array(value: Numeric) -> FloatArray:
    """Coerce a scalar or array to a float64 array."""
    return np.asarray(value, dtype=np.float64)


def scalarize(result: FloatArray, *inputs: Numeric) -> Numeric:
    """Return ``result`` as a float when every input was scalar, else as an array."""
    if all(isinstance(value, (float, int)) for value in inputs):
        return float(result)
    return result

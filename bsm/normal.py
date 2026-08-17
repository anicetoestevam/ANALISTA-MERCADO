from __future__ import annotations

import math
from typing import overload

import numpy as np

from bsm._numeric import FloatArray, Numeric, as_array, scalarize

__all__ = ["cdf", "pdf"]

_SQRT_2PI: float = math.sqrt(2.0 * math.pi)
_TAIL_SPLIT: float = 7.07106781186547
_CLIP: float = 40.0

_NUMERATOR: tuple[float, ...] = (
    0.0352624965998911,
    0.700383064443688,
    6.37396220353165,
    33.912866078383,
    112.079291497871,
    221.213596169931,
    220.206867912376,
)
_DENOMINATOR: tuple[float, ...] = (
    0.0883883476483184,
    1.75566716318264,
    16.064177579207,
    86.7807322029461,
    296.564248779674,
    637.333633378831,
    793.826512519948,
    440.413735824752,
)


def _horner(coefficients: tuple[float, ...], x: FloatArray) -> FloatArray:
    """Evaluate a polynomial by Horner's method."""
    result = np.full_like(x, coefficients[0])
    for coefficient in coefficients[1:]:
        result = result * x + coefficient
    return result


def _upper_tail(x_abs: FloatArray) -> FloatArray:
    """Evaluate :math:`\Phi(-|x|)` for non-negative ``x_abs``."""
    density = np.exp(-0.5 * x_abs * x_abs)

    polynomial = density * _horner(_NUMERATOR, x_abs) / _horner(_DENOMINATOR, x_abs)

    fraction = x_abs + 0.65
    for term in (4.0, 3.0, 2.0, 1.0):
        fraction = x_abs + term / fraction
    tail = density / (fraction * _SQRT_2PI)

    return np.where(x_abs < _TAIL_SPLIT, polynomial, tail)


@overload
def cdf(x: float) -> float: ...


@overload
def cdf(x: FloatArray) -> FloatArray: ...


def cdf(x: Numeric) -> Numeric:
    """Evaluate the standard normal cumulative distribution function."""
    values = as_array(x)
    magnitude = np.clip(np.abs(values), 0.0, _CLIP)
    tail = _upper_tail(magnitude)
    result = np.where(values > 0.0, 1.0 - tail, tail)
    return scalarize(result, x)


@overload
def pdf(x: float) -> float: ...


@overload
def pdf(x: FloatArray) -> FloatArray: ...


def pdf(x: Numeric) -> Numeric:
    """Evaluate the standard normal probability density function."""
    values = as_array(x)
    magnitude = np.clip(np.abs(values), 0.0, _CLIP)
    result = np.exp(-0.5 * magnitude * magnitude) / _SQRT_2PI
    return scalarize(result, x)

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bsm._numeric import FloatArray, Numeric, as_array, scalarize
from bsm.implied import implied_volatility
from bsm.pricing import call_price, put_price
from bsm.types import OptionKind

__all__ = ["JumpParameters", "jump_price", "volatility_smile"]

_TAIL_TOLERANCE = 1e-16
_MAX_TERMS = 2_000


@dataclass(frozen=True, slots=True)
class JumpParameters:
    """The three parameters governing the jump component."""

    intensity: float
    mean: float
    volatility: float

    def __post_init__(self) -> None:
        """Validate the jump parameters."""
        for name, value in (
            ("intensity", self.intensity),
            ("mean", self.mean),
            ("volatility", self.volatility),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.intensity < 0.0:
            raise ValueError(f"intensity must be non-negative, got {self.intensity!r}")
        if self.volatility < 0.0:
            raise ValueError(
                f"volatility must be non-negative, got {self.volatility!r}"
            )

    @property
    def expected_relative_size(self) -> float:
        """Return the mean proportional jump, :math:`k = e^{\mu_J + \delta^2/2} - 1`."""
        return math.exp(self.mean + 0.5 * self.volatility * self.volatility) - 1.0


def _term_count(intensity_time: float) -> int:
    """Count the Poisson terms needed before the tail is negligible."""
    if intensity_time <= 0.0:
        return 1

    cumulative = 0.0
    for count in range(1, _MAX_TERMS + 1):
        index = count - 1
        log_weight = (
            -intensity_time + index * math.log(intensity_time) - math.lgamma(index + 1)
        )
        weight = math.exp(log_weight)
        cumulative += weight
        if index > intensity_time and weight < _TAIL_TOLERANCE:
            return count
    raise ValueError(
        f"Poisson series has not converged after {_MAX_TERMS} terms"
    )


def jump_price(
    kind: OptionKind,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
    jumps: JumpParameters,
) -> Numeric:
    """Price a European option under Merton jump-diffusion."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    s, k, r, q, t, v = (as_array(argument) for argument in arguments)

    relative_size = jumps.expected_relative_size
    compensated_intensity = jumps.intensity * (1.0 + relative_size)
    intensity_time = compensated_intensity * t

    safe_maturity = np.where(t > 0.0, t, 1.0)
    safe_intensity_time = np.where(intensity_time > 0.0, intensity_time, 1.0)

    jump_variance = jumps.volatility * jumps.volatility
    log_growth = math.log1p(relative_size) if relative_size > -1.0 else -math.inf
    drift_offset = r - jumps.intensity * relative_size

    formula = call_price if kind is OptionKind.CALL else put_price
    total = np.zeros_like(s * k * r * q * t * v, dtype=np.float64)

    for index in range(_term_count(float(np.max(intensity_time)))):
        log_weight = (
            -intensity_time
            + index * np.log(safe_intensity_time)
            - math.lgamma(index + 1)
        )
        weight = np.where(
            intensity_time > 0.0, np.exp(log_weight), 1.0 if index == 0 else 0.0
        )
        conditional_volatility = np.sqrt(v * v + index * jump_variance / safe_maturity)
        conditional_rate = drift_offset + index * log_growth / safe_maturity
        total = total + weight * formula(
            s, k, conditional_rate, q, t, conditional_volatility
        )

    return scalarize(total, *arguments)


def volatility_smile(
    strikes: FloatArray,
    *,
    spot: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    volatility: float,
    jumps: JumpParameters,
) -> FloatArray:
    """Price under jump-diffusion, then invert through Black-Scholes."""
    if strikes.ndim != 1:
        raise ValueError(f"strikes must be one-dimensional, got {strikes.ndim}")

    prices = jump_price(
        OptionKind.CALL,
        spot,
        strikes,
        rate,
        dividend_yield,
        maturity,
        volatility,
        jumps,
    )
    return np.array(
        [
            implied_volatility(
                float(price),
                OptionKind.CALL,
                spot,
                float(strike),
                rate,
                dividend_yield,
                maturity,
            )
            for price, strike in zip(np.asarray(prices), strikes, strict=True)
        ],
        dtype=np.float64,
    )

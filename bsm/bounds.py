from __future__ import annotations

import numpy as np

from bsm._numeric import Numeric, as_array, scalarize
from bsm.types import OptionKind

__all__ = ["parity_residual", "price_bounds"]


def price_bounds(
    kind: OptionKind,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
) -> tuple[Numeric, Numeric]:
    """Return the no-arbitrage bounds on an option price."""
    s, k, r, q, t = (
        as_array(value) for value in (spot, strike, rate, dividend_yield, maturity)
    )
    arguments = (spot, strike, rate, dividend_yield, maturity)

    discounted_spot = s * np.exp(-q * t)
    discounted_strike = k * np.exp(-r * t)

    if kind is OptionKind.CALL:
        lower = np.maximum(discounted_spot - discounted_strike, 0.0)
        upper = discounted_spot
    else:
        lower = np.maximum(discounted_strike - discounted_spot, 0.0)
        upper = discounted_strike

    return scalarize(lower, *arguments), scalarize(upper, *arguments)


def parity_residual(
    call: Numeric,
    put: Numeric,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
) -> Numeric:
    """Measure the departure from put-call parity."""
    arguments = (call, put, spot, strike, rate, dividend_yield, maturity)
    c, p, s, k, r, q, t = (as_array(value) for value in arguments)
    residual = (c - p) - (s * np.exp(-q * t) - k * np.exp(-r * t))
    return scalarize(residual, *arguments)

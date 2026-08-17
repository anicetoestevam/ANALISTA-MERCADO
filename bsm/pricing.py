from __future__ import annotations

from typing import overload

import numpy as np

from bsm._numeric import FloatArray, Numeric, as_array, scalarize
from bsm.normal import cdf
from bsm.types import Contract, Market, OptionKind

__all__ = ["call_price", "d1_d2", "forward_price", "price", "put_price"]

_MIN_TOTAL_VOLATILITY: float = 1e-100


@overload
def forward_price(
    spot: float, rate: float, dividend_yield: float, maturity: float
) -> float: ...


@overload
def forward_price(
    spot: Numeric, rate: Numeric, dividend_yield: Numeric, maturity: Numeric
) -> FloatArray: ...


def forward_price(
    spot: Numeric, rate: Numeric, dividend_yield: Numeric, maturity: Numeric
) -> Numeric:
    """Compute the forward price of the underlying at maturity."""
    result = as_array(spot) * np.exp(
        (as_array(rate) - as_array(dividend_yield)) * as_array(maturity)
    )
    return scalarize(result, spot, rate, dividend_yield, maturity)


def _d1_d2_arrays(
    spot: FloatArray,
    strike: FloatArray,
    rate: FloatArray,
    dividend_yield: FloatArray,
    maturity: FloatArray,
    volatility: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute ``d1`` and ``d2`` on arrays, including the degenerate limits."""
    total_volatility = volatility * np.sqrt(maturity)
    log_moneyness = np.log(spot / strike)
    carry = (rate - dividend_yield) * maturity

    degenerate = total_volatility <= _MIN_TOTAL_VOLATILITY
    denominator = np.where(degenerate, 1.0, total_volatility)

    d1 = (
        log_moneyness + carry + 0.5 * volatility * volatility * maturity
    ) / denominator
    d2 = d1 - total_volatility

    limit = np.where(log_moneyness + carry > 0.0, np.inf, -np.inf)
    return np.where(degenerate, limit, d1), np.where(degenerate, limit, d2)


@overload
def d1_d2(
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    volatility: float,
) -> tuple[float, float]: ...


@overload
def d1_d2(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> tuple[FloatArray, FloatArray]: ...


def d1_d2(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> tuple[Numeric, Numeric]:
    """Compute the two Black-Scholes arguments to :math:`\Phi`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    d1, d2 = _d1_d2_arrays(*(as_array(argument) for argument in arguments))
    return scalarize(d1, *arguments), scalarize(d2, *arguments)


@overload
def call_price(
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    volatility: float,
) -> float: ...


@overload
def call_price(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> FloatArray: ...


def call_price(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Compute the price of a European call."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    s, k, r, q, t, v = (as_array(argument) for argument in arguments)
    d1, d2 = _d1_d2_arrays(s, k, r, q, t, v)
    discounted_spot = s * np.exp(-q * t)
    discounted_strike = k * np.exp(-r * t)
    result = discounted_spot * cdf(d1) - discounted_strike * cdf(d2)
    result = np.clip(
        result, np.maximum(discounted_spot - discounted_strike, 0.0), discounted_spot
    )
    return scalarize(result, *arguments)


@overload
def put_price(
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    volatility: float,
) -> float: ...


@overload
def put_price(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> FloatArray: ...


def put_price(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Compute the price of a European put."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    s, k, r, q, t, v = (as_array(argument) for argument in arguments)
    d1, d2 = _d1_d2_arrays(s, k, r, q, t, v)
    discounted_spot = s * np.exp(-q * t)
    discounted_strike = k * np.exp(-r * t)
    result = discounted_strike * cdf(-d2) - discounted_spot * cdf(-d1)
    result = np.clip(
        result, np.maximum(discounted_strike - discounted_spot, 0.0), discounted_strike
    )
    return scalarize(result, *arguments)


def price(contract: Contract, market: Market) -> float:
    """Price a contract against a market state."""
    formula = call_price if contract.kind is OptionKind.CALL else put_price
    return float(
        formula(
            market.spot,
            contract.strike,
            market.rate,
            market.dividend_yield,
            contract.maturity,
            market.volatility,
        )
    )

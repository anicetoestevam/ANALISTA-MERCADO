from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from bsm._numeric import BoolArray, FloatArray, Numeric, as_array, scalarize
from bsm.normal import cdf, pdf
from bsm.pricing import _MIN_TOTAL_VOLATILITY, _d1_d2_arrays
from bsm.types import Contract, Market, OptionKind

__all__ = ["Greeks", "delta", "gamma", "greeks", "rho", "theta", "vega"]


class _Common(NamedTuple):
    """Quantities every Greek shares, computed once per call."""

    spot: FloatArray
    strike: FloatArray
    rate: FloatArray
    dividend_yield: FloatArray
    maturity: FloatArray
    volatility: FloatArray
    d1: FloatArray
    d2: FloatArray
    discount_spot: FloatArray
    discount_strike: FloatArray
    degenerate: BoolArray


def _prepare(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> _Common:
    """Compute the quantities every Greek shares."""
    s, k, r, q, t, v = (
        as_array(value)
        for value in (spot, strike, rate, dividend_yield, maturity, volatility)
    )
    d1, d2 = _d1_d2_arrays(s, k, r, q, t, v)
    return _Common(
        spot=s,
        strike=k,
        rate=r,
        dividend_yield=q,
        maturity=t,
        volatility=v,
        d1=d1,
        d2=d2,
        discount_spot=np.exp(-q * t),
        discount_strike=np.exp(-r * t),
        degenerate=v * np.sqrt(t) <= _MIN_TOTAL_VOLATILITY,
    )


def delta(
    kind: OptionKind,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Sensitivity of the price to the underlying, :math:`\partial V / \partial S`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    common = _prepare(*arguments)
    if kind is OptionKind.CALL:
        result = common.discount_spot * cdf(common.d1)
    else:
        result = -common.discount_spot * cdf(-common.d1)
    return scalarize(result, *arguments)


def gamma(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Curvature with respect to the underlying, :math:`\partial^2 V / \partial S^2`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    common = _prepare(*arguments)
    denominator = common.spot * common.volatility * np.sqrt(common.maturity)
    safe = np.where(common.degenerate, 1.0, denominator)
    result = np.where(
        common.degenerate, 0.0, common.discount_spot * pdf(common.d1) / safe
    )
    return scalarize(result, *arguments)


def vega(
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Sensitivity to volatility, :math:`\partial V / \partial \sigma`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    common = _prepare(*arguments)
    result = (
        common.spot * common.discount_spot * pdf(common.d1) * np.sqrt(common.maturity)
    )
    return scalarize(result, *arguments)


def theta(
    kind: OptionKind,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Sensitivity to the passage of time, :math:`\partial V / \partial t`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    s, k, r, q, t, v, d1, d2, discount_spot, discount_strike, degenerate = _prepare(
        *arguments
    )

    root_time = np.sqrt(t)
    safe_root_time = np.where(degenerate, 1.0, root_time)
    decay = np.where(
        degenerate, 0.0, -s * discount_spot * pdf(d1) * v / (2.0 * safe_root_time)
    )

    if kind is OptionKind.CALL:
        result = (
            decay - r * k * discount_strike * cdf(d2) + q * s * discount_spot * cdf(d1)
        )
    else:
        result = (
            decay
            + r * k * discount_strike * cdf(-d2)
            - q * s * discount_spot * cdf(-d1)
        )
    return scalarize(result, *arguments)


def rho(
    kind: OptionKind,
    spot: Numeric,
    strike: Numeric,
    rate: Numeric,
    dividend_yield: Numeric,
    maturity: Numeric,
    volatility: Numeric,
) -> Numeric:
    """Sensitivity to the risk-free rate, :math:`\partial V / \partial r`."""
    arguments = (spot, strike, rate, dividend_yield, maturity, volatility)
    common = _prepare(*arguments)
    scale = common.strike * common.maturity * common.discount_strike
    if kind is OptionKind.CALL:
        result = scale * cdf(common.d2)
    else:
        result = -scale * cdf(-common.d2)
    return scalarize(result, *arguments)


@dataclass(frozen=True, slots=True)
class Greeks:
    """The five first- and second-order sensitivities of an option price."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def greeks(contract: Contract, market: Market) -> Greeks:
    """Compute all five Greeks for a contract against a market state."""
    arguments = (
        market.spot,
        contract.strike,
        market.rate,
        market.dividend_yield,
        contract.maturity,
        market.volatility,
    )
    return Greeks(
        delta=float(delta(contract.kind, *arguments)),
        gamma=float(gamma(*arguments)),
        vega=float(vega(*arguments)),
        theta=float(theta(contract.kind, *arguments)),
        rho=float(rho(contract.kind, *arguments)),
    )

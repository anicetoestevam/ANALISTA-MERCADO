from __future__ import annotations

from bsm.bounds import price_bounds
from bsm.pricing import call_price, put_price
from bsm.roots import RootFindingError, brentq
from bsm.types import Contract, Market, OptionKind

__all__ = [
    "ImpliedVolatilityError",
    "NoMaturityRemaining",
    "PriceOutsideBounds",
    "SolverFailed",
    "implied_volatility",
    "implied_volatility_for",
]

_MAX_VOLATILITY: float = 100.0
_INITIAL_UPPER: float = 1.0


class ImpliedVolatilityError(ValueError):
    """Base class for failures to invert the pricing map."""


class PriceOutsideBounds(ImpliedVolatilityError):
    """The observed price admits no implied volatility."""


class NoMaturityRemaining(ImpliedVolatilityError):
    """The contract has expired, so its price carries no volatility information."""


class SolverFailed(ImpliedVolatilityError):
    """The price lies within bounds but the root-finder did not converge."""


def implied_volatility(
    price: float,
    kind: OptionKind,
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    *,
    tolerance: float = 1e-12,
) -> float:
    """Recover the volatility implied by an observed option price."""
    if maturity <= 0.0:
        raise NoMaturityRemaining("expired contracts carry no volatility information")

    lower_bound, upper_bound = price_bounds(
        kind, spot, strike, rate, dividend_yield, maturity
    )

    if price < lower_bound:
        raise PriceOutsideBounds(
            f"price {price:g} is below the lower no-arbitrage bound {lower_bound:g}"
        )
    if price >= upper_bound:
        raise PriceOutsideBounds(
            f"price {price:g} is not below the upper bound {upper_bound:g}"
        )
    if price == lower_bound:
        return 0.0

    formula = call_price if kind is OptionKind.CALL else put_price

    def residual(volatility: float) -> float:
        return (
            float(formula(spot, strike, rate, dividend_yield, maturity, volatility))
            - price
        )

    upper = _INITIAL_UPPER
    while residual(upper) < 0.0:
        upper *= 2.0
        if upper > _MAX_VOLATILITY:
            raise SolverFailed(
                f"no volatility below {_MAX_VOLATILITY:g} reproduces price {price:g}"
            )

    try:
        return brentq(residual, 0.0, upper, xtol=tolerance)
    except RootFindingError as error:
        raise SolverFailed(f"bracketed solve failed for price {price:g}") from error


def implied_volatility_for(
    price: float, contract: Contract, market: Market, *, tolerance: float = 1e-12
) -> float:
    """Recover implied volatility for a contract and market state."""
    return implied_volatility(
        price,
        contract.kind,
        market.spot,
        contract.strike,
        market.rate,
        market.dividend_yield,
        contract.maturity,
        tolerance=tolerance,
    )

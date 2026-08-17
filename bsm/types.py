from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

__all__ = ["Contract", "Market", "OptionKind"]


class OptionKind(StrEnum):
    """Whether an option confers the right to buy or to sell."""

    CALL = "call"
    PUT = "put"


def _require_finite(value: float, name: str) -> None:
    """Raise :class:`ValueError` unless ``value`` is a finite real number."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class Contract:
    """The terms of a European option.

    Parameters
    ----------
    strike
        Exercise price, strictly positive.
    maturity
        Time to expiry in years, non-negative.
    kind
        Call or put.
    """

    strike: float
    maturity: float
    kind: OptionKind

    def __post_init__(self) -> None:
        """Validate the contract terms."""
        _require_finite(self.strike, "strike")
        _require_finite(self.maturity, "maturity")
        if self.strike <= 0.0:
            raise ValueError(f"strike must be strictly positive, got {self.strike!r}")
        if self.maturity < 0.0:
            raise ValueError(f"maturity must be non-negative, got {self.maturity!r}")

    @property
    def is_expired(self) -> bool:
        """Whether the contract has reached expiry."""
        return self.maturity == 0.0


@dataclass(frozen=True, slots=True)
class Market:
    """The market state an option is priced against.

    Parameters
    ----------
    spot
        Current price of the underlying, strictly positive.
    rate
        Continuously compounded risk-free rate, as a decimal.
    volatility
        Annualised volatility of the underlying, as a decimal, non-negative.
    dividend_yield
        Continuous dividend yield, as a decimal. Defaults to zero.
    """

    spot: float
    rate: float
    volatility: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        """Validate the market state."""
        _require_finite(self.spot, "spot")
        _require_finite(self.rate, "rate")
        _require_finite(self.volatility, "volatility")
        _require_finite(self.dividend_yield, "dividend_yield")
        if self.spot <= 0.0:
            raise ValueError(f"spot must be strictly positive, got {self.spot!r}")
        if self.volatility < 0.0:
            raise ValueError(
                f"volatility must be non-negative, got {self.volatility!r}"
            )

from __future__ import annotations

from collections.abc import Callable

__all__ = ["BracketError", "ConvergenceError", "RootFindingError", "brentq"]


def _opposite_signs(x: float, y: float) -> bool:
    """Report whether two nonzero values straddle zero."""
    return (x > 0.0) != (y > 0.0)


def _interpolate(
    a: float, b: float, c: float, fa: float, fb: float, fc: float
) -> float | None:
    """Propose a step by inverse quadratic interpolation, or a secant step."""
    if fa != fc and fb != fc:
        first = (fa - fb) * (fa - fc)
        second = (fb - fa) * (fb - fc)
        third = (fc - fa) * (fc - fb)
        if first != 0.0 and second != 0.0 and third != 0.0:
            return a * fb * fc / first + b * fa * fc / second + c * fa * fb / third

    if fb != fa:
        return b - fb * (b - a) / (fb - fa)

    return None


class RootFindingError(ValueError):
    """Base class for failures in :func:`brentq`."""


class BracketError(RootFindingError):
    """The supplied interval does not bracket a root."""


class ConvergenceError(RootFindingError):
    """The iteration limit was reached before the tolerance was met."""


def brentq(
    f: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    max_iterations: int = 100,
) -> float:
    """Find a root of ``f`` in ``[lower, upper]`` by Brent's method."""
    if xtol <= 0.0:
        raise ValueError(f"xtol must be positive, got {xtol!r}")

    a, b = lower, upper
    fa, fb = f(a), f(b)

    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if not _opposite_signs(fa, fb):
        raise BracketError(
            f"f({a!r}) = {fa:g} and f({b!r}) = {fb:g} have the same sign"
        )

    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa

    c, fc = a, fa
    d = b - a
    bisected = True

    for _ in range(max_iterations):
        tolerance = xtol + rtol * abs(b)
        if fb == 0.0 or abs(b - a) < tolerance:
            return b

        interpolated = _interpolate(a, b, c, fa, fb, fc)

        low, high = sorted(((3.0 * a + b) / 4.0, b))
        if (
            interpolated is None
            or not low < interpolated < high
            or (bisected and abs(interpolated - b) >= abs(b - c) / 2.0)
            or (not bisected and abs(interpolated - b) >= abs(c - d) / 2.0)
            or (bisected and abs(b - c) < tolerance)
            or (not bisected and abs(c - d) < tolerance)
        ):
            proposal = 0.5 * (a + b)
            bisected = True
        else:
            proposal = interpolated
            bisected = False

        f_proposal = f(proposal)
        if f_proposal == 0.0:
            return proposal

        d, c, fc = c, b, fb

        if _opposite_signs(fa, f_proposal):
            b, fb = proposal, f_proposal
        else:
            a, fa = proposal, f_proposal

        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa

    raise ConvergenceError(
        f"no root located to within {xtol!r} after {max_iterations} iterations"
    )

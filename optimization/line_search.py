# Minimize a scalar objective along a search direction with Golden Section interval
# reduction.

from dataclasses import dataclass
import math


# Return the trial and the final bracket width so callers can distinguish success from a
# budget limit.
@dataclass(frozen=True)
class LineResult:
    alpha: float
    value: float
    iterations: int
    width: float
    converged: bool


def golden_section(function, lower=0.0, upper=1.0, tolerance=1e-10, max_iterations=200,
                   *, include_endpoints=False):
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("The search interval must have finite ordered endpoints.")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError("The line tolerance must be positive and finite.")
    if max_iterations < 1:
        raise ValueError("The line iteration limit must be positive.")
    # Choose interior points at the golden ratio so one point and its evaluation survive
    # each contraction.
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lower), float(upper)
    c, d = b-ratio*(b-a), a+ratio*(b-a)
    fc, fd = function(c), function(d)
    count = 0
    # Compare the two interior values to discard the outer part of the interval on the
    # larger-value side.
    while b-a > tolerance and count < max_iterations:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b-ratio*(b-a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a+ratio*(b-a)
            fd = function(d)
        count += 1
    alpha, value = (c, fc) if fc <= fd else (d, fd)
    if include_endpoints:
        # An exact boundary candidate wins a tie in the closed interval.
        alpha, value = min(
            ((lower, function(lower)), (upper, function(upper)), (alpha, value)),
            key=lambda candidate: candidate[1],
        )
    return LineResult(alpha, value, count, b-a, b-a <= tolerance)

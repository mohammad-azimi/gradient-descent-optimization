# Build auxiliary objectives for the exterior penalty and logarithmic barrier methods.

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from ..minimizer import OptimizationResult, OptimizationSettings, minimize
from .extreme_points import solve_extreme_points
from .model import LinearProgram, matrix_rank, violations


OUTER_METHODS = {"BFGS": "bfgs_golden", "Broyden": "broyden_golden", "Newton": "newton_solve_golden"}


# Keep the outer schedule, inner solver limits and line-search parameters together.
@dataclass(frozen=True)
class PenaltySettings:
    coefficient: float = 1.0
    factor: float = 10.0
    outer_tolerance: float = 1e-6
    feasibility_tolerance: float = 1e-6
    inner_tolerance: float = 2e-6
    max_outer: int = 20
    max_inner: int = 200
    method: str = "BFGS"
    line_reduction: float = 0.5
    armijo: float = 0.1
    max_backtracks: int = 100

    def validate(self, barrier):
        for name in ("coefficient", "outer_tolerance", "feasibility_tolerance", "inner_tolerance"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive.")
        # A shrinking barrier approaches the constrained optimum from the interior. An
        # increasing exterior coefficient makes violations more expensive.
        valid_factor = 0 < self.factor < 1 if barrier else self.factor > 1
        if not (math.isfinite(self.factor) and valid_factor):
            raise ValueError("Use a reduction factor in (0, 1)." if barrier else "Use a growth factor greater than 1.")
        for name in ("max_outer", "max_inner", "max_backtracks"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.method not in OUTER_METHODS or (not barrier and self.method == "Newton"):
            raise ValueError("Choose Newton, BFGS or Broyden." if barrier else "Choose BFGS or Broyden.")
        if not 0 < self.line_reduction < 1 or not 0 < self.armijo < 1:
            raise ValueError("The Armijo coefficient and step reduction must be in (0, 1).")


EXTERIOR_DEFAULT = PenaltySettings()
BARRIER_DEFAULT = PenaltySettings(factor=0.1)


# Record an outer stage with the objective, feasibility and complete inner history.
@dataclass(frozen=True)
class PenaltyStage:
    iteration: int
    coefficient: float
    point: tuple
    value: float
    auxiliary: float
    term: float
    weighted_term: float
    inequality_violation: float
    equality_violation: float
    minimum_slack: float | None
    minimum_accepted_slack: float | None
    estimated_gap: float | None
    condition: float | None
    inner: OptimizationResult
    status: str


# Keep the last available approximation even if a stage ends before convergence.
@dataclass(frozen=True)
class PenaltyResult:
    status: str
    detail: str
    initial: tuple | None
    history: tuple
    elapsed_seconds: float
    settings: PenaltySettings

    @property
    def final(self):
        return self.history[-1] if self.history else None


# Use the signed linear objective plus R times the squared violation penalty.
class ExteriorObjective:
    key = "exterior_quadratic"

    def __init__(self, problem, coefficient):
        self.G, self.h, self.E, self.f = problem.constraints()
        self.c = problem.objective_for_minimization
        self.coefficient = coefficient

    # Penalize positive inequality excess and either sign of an equality error.
    def residuals(self, x):
        return np.maximum(self.G @ x - self.h, 0), self.E @ x - self.f

    def term(self, x):
        inequality, equality = self.residuals(x)
        return float(inequality @ inequality + equality @ equality)

    def value(self, x):
        return float(self.c @ x + self.coefficient * self.term(x))

    # Apply the chain rule to the two squared residual vectors.
    def gradient(self, x):
        inequality, equality = self.residuals(x)
        return self.c + 2 * self.coefficient * (self.G.T @ inequality + self.E.T @ equality)

    # Evaluate a trial increment by factoring differences of squares to reduce cancellation.
    def change(self, x, displacement, gradient):
        g = self.G @ x - self.h
        h = self.E @ x - self.f
        delta_g, delta_h = self.G @ displacement, self.E @ displacement
        old, new = np.maximum(g, 0), np.maximum(g + delta_g, 0)
        difference = np.where((g > 0) & (g + delta_g > 0), delta_g, new - old)
        relative = (new + old) @ difference + (2 * h + delta_h) @ delta_h
        return float(self.c @ displacement + self.coefficient * relative)

    # Estimate conditioning from equality rows and currently violated inequalities.
    def condition(self, x):
        active = self.G[self.G @ x - self.h > 0]
        return _condition(active.T @ active + self.E.T @ self.E)


# Use a logarithmic term that grows as a positive slack approaches zero.
class BarrierObjective:
    key = "interior_logarithmic"

    def __init__(self, problem, coefficient):
        self.G, self.h, self.E, self.f = problem.constraints()
        if self.f.size:
            raise ValueError("The logarithmic barrier requires the inequality-only model.")
        self.c = problem.objective_for_minimization
        self.coefficient = coefficient

    def slacks(self, x):
        return self.h - self.G @ x

    def term(self, x):
        slack = self.slacks(x)
        if np.any(slack <= 0):
            return math.inf
        return float(-np.log(slack).sum())

    def value(self, x):
        return float(self.c @ x + self.coefficient * self.term(x))

    def gradient(self, x):
        slack = self.slacks(x)
        if np.any(slack <= 0):
            raise ValueError("The barrier gradient requires positive slack.")
        return self.c + self.coefficient * (self.G.T @ (1 / slack))

    # Weight each constraint normal by the reciprocal slack before forming the Gram matrix.
    def hessian(self, x):
        slack = self.slacks(x)
        if np.any(slack <= 0):
            raise ValueError("The barrier Hessian requires positive slack.")
        scaled = self.G / slack[:, None]
        return self.coefficient * (scaled.T @ scaled)

    # Use log1p for the relative change of each slack during a trial step.
    def change(self, x, displacement, gradient):
        slack = self.slacks(x)
        if np.any(self.slacks(x + displacement) <= 0):
            return math.inf
        ratio = (self.G @ displacement) / slack
        if np.any(ratio >= 1):
            return math.inf
        return float(self.c @ displacement - self.coefficient * np.log1p(-ratio).sum())

    # Stop at 99 percent of the nearest boundary hit along the search direction.
    def maximum_step(self, x, direction):
        shrink = self.G @ direction
        moving_to_boundary = shrink > 0
        return float(0.99 * np.min(self.slacks(x)[moving_to_boundary] / shrink[moving_to_boundary],
                                   initial=math.inf))

    def condition(self, x):
        return _condition(self.hessian(x))


# Return a finite condition estimate for diagnostics when the matrix allows one.
def _condition(matrix):
    if not np.isfinite(matrix).all():
        return None
    try:
        value = float(np.linalg.cond(matrix))
    except np.linalg.LinAlgError:
        return None
    return value if math.isfinite(value) else None


def strict_feasible_start(problem):
    """Solve a bounded margin objective by enumeration, in original variables plus the margin."""
    barrier = BarrierObjective(problem, 1.0)
    G, h = barrier.G, barrier.h
    if not h.size:
        return np.zeros(problem.c.size)
    scales = np.maximum(np.max(np.abs(G), axis=1), np.abs(h))
    scales = np.where(scales > 0, scales, 1)
    # Maximize a shared scaled slack margin. Cap it at one so Phase I also works when the
    # margin has no finite upper bound.
    aux_A = np.vstack((np.column_stack((G / scales[:, None], np.ones(h.size))),
                       np.r_[np.zeros(problem.c.size), 1]))
    name = "margin"
    while name in problem.names:
        name += "_"
    aux = LinearProgram("max", np.r_[np.zeros(problem.c.size), 1], aux_A,
                        np.r_[h / scales, 1], ("<=",) * (h.size + 1),
                        ("free",) * problem.c.size + ("nonnegative",), problem.names + (name,))
    reference = solve_extreme_points(aux)
    if reference.status == "optimal" and reference.value > 1e-9:
        point = np.array(reference.best_point[:-1])
        if np.all(barrier.slacks(point) > 0):
            return point
    return None


# Run the outer continuation with an increasing exterior penalty coefficient.
def solve_exterior(problem, settings=EXTERIOR_DEFAULT, start=None, *, reference=None):
    return _solve(problem, settings, start, reference, barrier=False)


# Run the outer continuation with a decreasing logarithmic barrier coefficient.
def solve_barrier(problem, settings=BARRIER_DEFAULT, start=None, *, reference=None):
    return _solve(problem, settings, start, reference, barrier=True)


# Share iteration, result collection and termination logic between the two outer methods.
def _solve(problem, settings, start, reference, barrier):
    time_start = perf_counter()
    settings.validate(barrier)
    history = []
    initial = None

    def result(status, detail):
        return PenaltyResult(status, detail, initial, tuple(history), perf_counter() - time_start, settings)

    if barrier and "=" in problem.relations:
        raise ValueError("Pass the inequality-only model to the logarithmic barrier.")
    if start is not None:
        start = np.asarray(start, dtype=float)
        if start.shape != problem.c.shape or not np.isfinite(start).all():
            raise ValueError(f"The starting point must contain {problem.c.size} finite values.")
    # Use the reference search to rule out models without a certified finite optimum. The
    # numerical start is selected below.
    reference = solve_extreme_points(problem) if reference is None else reference
    if reference.status != "optimal":
        return result(reference.status, reference.detail)
    G, h, E, f = problem.constraints()
    if barrier:
        if start is not None and np.any(h - G @ start <= 0):
            return result("invalid_start", "The manual start must have positive slack in every inequality and bound.")
        # A flat objective direction that increases slack can drive the logarithmic
        # auxiliary objective downward indefinitely.
        if any(np.any(G @ ray < -1e-9) for ray in reference.flat_rays):
            return result("barrier_unbounded", "A zero-cost direction increases slack without bound.")
        if start is None:
            start = strict_feasible_start(problem)
        if start is None:
            return result("no_strict_start", "Phase I did not establish a strictly feasible starting point.")
        if matrix_rank(G) < problem.c.size:
            return result("rank_deficient", "The constraint normals do not span the space of the barrier variables.")
    elif start is None:
        start = np.zeros(problem.c.size)

    initial = x = tuple(start)
    coefficient = settings.coefficient
    objective_type = BarrierObjective if barrier else ExteriorObjective
    for iteration in range(1, settings.max_outer + 1):
        if not (math.isfinite(coefficient) and 0 < coefficient <= np.finfo(float).max / 2):
            return result("coefficient_limit", "The next coefficient is outside a usable floating-point range.")
        objective = objective_type(problem, coefficient)
        inner_settings = OptimizationSettings(initial_point=x, max_iterations=settings.max_inner,
                                              tolerance=settings.inner_tolerance, matrix_rcond=1e-14,
                                              armijo_epsilon=settings.armijo,
                                              reduction_factor=settings.line_reduction,
                                              max_backtracks=settings.max_backtracks)
        # Solve this fixed-coefficient auxiliary problem with the selected safeguarded inner
        # method.
        inner = minimize(objective, OUTER_METHODS[settings.method], inner_settings, safeguarded=True)
        last = inner.history[-1]
        # Reuse the latest inner point as the starting point for the next outer stage.
        x = last.point
        term = objective.term(np.array(x))
        weighted = term * coefficient
        inequality, equality = violations(G, h, E, f, x)
        slack = accepted_slack = estimate = None
        if barrier:
            slack = float(np.min(h - G @ x))
            accepted_slack = min(float(np.min(h - G @ row.point)) for row in inner.history)
            # Use m times mu as the barrier gap estimate and track strict feasibility for
            # every accepted inner iterate.
            estimate = h.size * coefficient
        # Check the outer criterion and feasibility here. The status below also requires inner
        # convergence.
        criterion = estimate if barrier else weighted
        meets_tolerance = (criterion < settings.outer_tolerance
                           and max(inequality, equality) <= settings.feasibility_tolerance
                           and (not barrier or accepted_slack > 0))
        if inner.status != "converged":
            status = "inner_failed"
        elif meets_tolerance:
            status = "converged"
        elif iteration == settings.max_outer:
            status = "max_outer"
        else:
            status = "continue"
        history.append(PenaltyStage(iteration, coefficient, x, float(problem.c @ x), last.value,
                                    term, weighted, inequality, equality, slack, accepted_slack,
                                    estimate, objective.condition(np.array(x)), inner, status))
        if status == "inner_failed":
            return result(status, f"Outer stage {iteration}: {inner.status}. {inner.detail}".strip())
        if status == "converged":
            return result(status, "The inner stationarity, outer accuracy and feasibility checks passed.")
        coefficient *= settings.factor
    return result("max_outer", "The outer iteration limit was reached.")

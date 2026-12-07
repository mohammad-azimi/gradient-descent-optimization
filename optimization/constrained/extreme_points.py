from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter

import numpy as np
from scipy.linalg import qr

from .model import canonical, matrix_rank


@dataclass(frozen=True)
class Basis:
    columns: tuple
    det_sign: int
    log_abs_det: float | None
    rank: int
    condition: float | None
    status: str
    basic: tuple | None = None
    vector: tuple | None = None
    point: tuple | None = None
    residual: float | None = None
    value: float | None = None
    degenerate: bool = False


@dataclass(frozen=True)
class Point:
    coordinates: tuple
    basis_numbers: tuple
    value: float
    extreme: bool = False


@dataclass(frozen=True)
class ExtremeResult:
    status: str
    detail: str
    independent_rows: tuple
    bases: tuple
    canonical_points: tuple
    points: tuple
    best_point: tuple | None
    best_value: float | None
    multiple_optima: bool
    improving_ray: tuple | None
    flat_rays: tuple
    recession_rays: tuple
    elapsed_seconds: float

    @property
    def vertices(self):
        return tuple(point for point in self.points if point.extreme)

    @property
    def feasible_bases(self):
        return sum(basis.status == "feasible" for basis in self.bases)

    @property
    def value(self):
        return self.best_value if self.status == "optimal" else None


@dataclass(frozen=True)
class DualityCheck:
    gap: float
    row_complementarity: tuple
    bound_complementarity: tuple


def duality_check(primal, primary, dual, secondary):
    if primary.status != "optimal" or secondary.status != "optimal":
        return None
    x, y = np.array(primary.best_point), np.array(secondary.best_point)
    return DualityCheck(abs(primary.value - secondary.value), tuple(y * (primal.b - primal.A @ x)),
                        tuple(x * (primal.c - dual.A @ y)))


def _relative_residual(A, b, x):
    return float(np.max(np.abs(A @ x - b) / (1 + np.abs(b) + np.abs(A) @ np.abs(x)), initial=0))


def _independent_system(A, b, tolerance, rcond):
    if not b.size:
        return (), A, b, ""
    scales = np.max(np.abs(A), axis=1)
    scales = np.where(scales > 0, scales, 1)
    scaled = A / scales[:, None]
    rhs = b / scales
    if not np.isfinite(rhs).all():
        return (), scaled, rhs, "numerical_failure"
    rank = matrix_rank(scaled, rcond)
    if rank == b.size:
        return tuple(range(rank)), scaled, rhs, ""
    if rank < matrix_rank(scaled, 4 * max(scaled.shape) * np.finfo(float).eps):
        return (), scaled, rhs, "numerical_failure"
    _, _, pivots = qr(scaled.T, mode="economic", pivoting=True)
    rows = tuple(sorted(int(row) for row in pivots[:rank]))
    if rank:
        probe = np.linalg.lstsq(scaled[list(rows)], rhs[list(rows)], rcond=rcond)[0]
    else:
        probe = np.zeros(A.shape[1])
    if not np.isfinite(probe).all():
        return rows, scaled, rhs, "numerical_failure"
    if _relative_residual(scaled, rhs, probe) > tolerance:
        return rows, scaled, rhs, "inconsistent"
    return rows, scaled, rhs, ""


def _enumerate(A, b, reconstruct, c, tolerance, rcond, max_bases):
    rows, scaled, rhs, problem = _independent_system(A, b, tolerance, rcond)
    if problem:
        return rows, (), problem
    row_indices = list(rows)
    m, n = len(rows), A.shape[1]
    if max_bases is not None and math.comb(n, m) > max_bases:
        return rows, (), "basis_limit"
    working = scaled[row_indices, :]
    unscaled = A[row_indices, :]
    working_rhs = rhs[row_indices]
    bases = []
    for columns in combinations(range(n), m):
        B = working[:, columns]
        sign, log_abs_det = np.linalg.slogdet(unscaled[:, columns])
        det_fields = (int(sign), float(log_abs_det) if math.isfinite(log_abs_det) else None)
        singular = np.linalg.svd(B, compute_uv=False)
        rank = int(np.count_nonzero(singular > rcond * singular[0])) if m else 0
        condition = float(singular[0] / singular[-1]) if m and singular[-1] > 0 else None
        if condition is not None and not math.isfinite(condition):
            condition = None
        fields = (columns, *det_fields, rank, condition)
        if rank < m or sign == 0:
            floor = 4 * max(m, 1) * np.finfo(float).eps
            resolvable = bool(m and singular[-1] > floor * singular[0])
            bases.append(Basis(*fields, "ill_conditioned" if resolvable else "singular"))
            continue
        try:
            basic = np.linalg.solve(B, working_rhs)
        except np.linalg.LinAlgError:
            bases.append(Basis(*fields, "solve_failed"))
            continue
        if not np.isfinite(basic).all():
            bases.append(Basis(*fields, "solve_failed"))
            continue
        if np.any(basic < -tolerance):
            bases.append(Basis(*fields, "negative_basic_variable", basic=tuple(basic)))
            continue
        vector = np.zeros(n)
        vector[list(columns)] = np.maximum(basic, 0)
        residual = _relative_residual(scaled, rhs, vector)
        point = reconstruct @ vector
        value = float(c @ point)
        if (not math.isfinite(residual) or residual > tolerance or not np.isfinite(point).all()
                or not math.isfinite(value)):
            bases.append(Basis(*fields, "residual_failed", basic=tuple(basic)))
            continue
        bases.append(Basis(*fields, "feasible", tuple(basic), tuple(vector), tuple(point), residual, value, bool(np.any(basic <= tolerance))))

    uncertain = {"ill_conditioned", "solve_failed", "residual_failed"}
    return rows, tuple(bases), "numerical_failure" if any(basis.status in uncertain for basis in bases) else ""


def _unique_points(bases, attribute, tolerance, is_extreme=None):
    points = []
    for number, basis in enumerate(bases, 1):
        coordinates = getattr(basis, attribute)
        if coordinates is None:
            continue
        found = next((entry for entry in points if np.allclose(
            coordinates, entry[0], atol=tolerance, rtol=tolerance)), None)
        if found is None:
            points.append((coordinates, [number], basis.value))
        else:
            found[1].append(number)
    return tuple(Point(coords, tuple(numbers), value, is_extreme(coords) if is_extreme else False)
                 for coords, numbers, value in points)


def solve_extreme_points(problem, *, tolerance=1e-9, rcond=1e-12, max_bases=100_000):
    """Enumerate canonical bases and separately check the objective on recession directions."""
    if not (0 < rcond < tolerance < 1):
        raise ValueError("Require 0 < rank tolerance < feasibility tolerance < 1.")
    if max_bases is not None and (not isinstance(max_bases, int) or max_bases < 1):
        raise ValueError("The basis budget must be a positive integer or None.")
    start = perf_counter()
    transform = canonical(problem)
    A, b = transform.model.A, transform.model.b
    mapping = transform.to_original
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rows, bases, issue = _enumerate(A, b, mapping, problem.c, tolerance, rcond, max_bases)
        G, h, E, f = problem.constraints()

        def is_extreme(x):
            scale = 1 + np.abs(h) + np.abs(G) @ np.abs(x)
            active = np.abs(G @ x - h) <= tolerance * scale
            return matrix_rank(np.vstack((E, G[active])), rcond) == len(x)

        basic_points = _unique_points(bases, "vector", tolerance)
        points = _unique_points(bases, "point", tolerance, is_extreme)
        best = (max if problem.sense == "max" else min)(points, key=lambda p: p.value, default=None)
        ray, flat_rays, recession_rays = None, (), ()
        multiple = False
        if best and not issue:
            # Normalize the signed/split variables. The equality rows determine the remaining slacks.
            normalization = np.any(mapping != 0, axis=0).astype(float)
            ray_A = np.vstack((A, normalization))
            ray_b = np.r_[np.zeros(b.size), 1.0]
            _, ray_bases, ray_issue = _enumerate(ray_A, ray_b, mapping, problem.c,
                                                tolerance, rcond, max_bases)
            directions = _unique_points(ray_bases, "point", tolerance)
            directions = tuple(p for p in directions if np.linalg.norm(p.coordinates, np.inf) > tolerance)
            recession_rays = tuple(p.coordinates for p in directions)
            objective_scale = float(np.linalg.norm(problem.c, np.inf))
            objective_tolerance = tolerance * objective_scale
            direction_sign = 1 if problem.sense == "max" else -1
            def directional_tolerance(point):
                return tolerance * float(np.abs(problem.c) @ np.abs(point.coordinates))

            ray = next((p.coordinates for p in directions
                        if direction_sign * p.value > directional_tolerance(p)), None)
            flat_rays = tuple(p.coordinates for p in directions
                              if abs(p.value) <= directional_tolerance(p))
            multiple = bool(flat_rays) or sum(
                abs(point.value - best.value) <= objective_tolerance * max(
                    1.0, np.linalg.norm(best.coordinates, np.inf))
                for point in points
            ) > 1
            if ray is not None:
                issue = "unbounded"
            elif ray_issue != "inconsistent":
                issue = ray_issue

    statuses = {
        "inconsistent": ("infeasible", "The canonical equality equations are inconsistent."),
        "numerical_failure": ("numerical_failure", "A basis or rank check was inconclusive at the selected tolerances."),
        "basis_limit": ("basis_limit", "The number of bases exceeds the configured enumeration budget."),
        "unbounded": ("unbounded", "A feasible point and a direction that improves the objective were found."),
    }
    if issue:
        status, detail = statuses[issue]
    elif best is None:
        status, detail = "infeasible", "The enumeration found no feasible basic solution."
    else:
        status, detail = "optimal", "A best basic feasible solution exists and the recession test found no improving ray."
    return ExtremeResult(status, detail, rows, bases, basic_points, points,
                         best.coordinates if best else None, best.value if best else None,
                         multiple if status == "optimal" else False, ray, flat_rays, recession_rays,
                         perf_counter() - start)

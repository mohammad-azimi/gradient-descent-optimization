# Run the three constrained practical tasks and prepare comparison, validation and export
# data.

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linprog

from ..exports import write_csv, write_json
from .extreme_points import duality_check, solve_extreme_points
from .model import canonical, dual_of, symmetrical, violations
from .penalty import BARRIER_DEFAULT, EXTERIOR_DEFAULT, solve_barrier, solve_exterior


TASKS = ("extreme", "exterior", "barrier")
PROBLEM_NAMES = {"primal": "Original primal", "dual": "Original dual", "modified": "Modified primal"}
METHOD_NAMES = {"extreme": "Extreme points", "exterior": "Exterior penalty", "barrier": "Interior barrier"}


# Group problem snapshots with exact references and numerical approximations.
@dataclass(frozen=True)
class Study:
    problems: dict
    references: dict
    approximations: dict

    @property
    def duality(self):
        if "primal" in self.references and "dual" in self.references:
            return duality_check(self.problems["primal"], self.references["primal"],
                                 self.problems["dual"], self.references["dual"])
        return None


# Dispatch the selected tasks on the original primal, its dual and the modified primal.
def run_study(problem, tasks=TASKS, exterior=EXTERIOR_DEFAULT, barrier=BARRIER_DEFAULT,
              starts=None, previous=None):
    if not tasks or any(task not in TASKS for task in tasks):
        raise ValueError("Select at least one of the three tasks.")
    models = {"primal": problem, "dual": dual_of(problem), "modified": problem.without_equalities()}
    references = {}
    approximations = {}
    if previous is not None:
        # The GUI snapshots the problem object and invalidates results on any change.
        if problem is not previous.problems["primal"]:
            raise ValueError("A previous study can only be extended for the same problem snapshot.")
        references.update(previous.references)
        approximations.update(previous.approximations)
    starts = {} if starts is None else starts
    # Exterior runs use the original primal and dual. The barrier runs on the modified problem.
    keys = []
    if "extreme" in tasks or "exterior" in tasks:
        keys.extend(("primal", "dual"))
    if "barrier" in tasks:
        keys.append("modified")
    for key in keys:
        if key not in references:
            references[key] = solve_extreme_points(models[key])
        if "exterior" in tasks and key in ("primal", "dual"):
            approximations[key] = solve_exterior(models[key], exterior, starts.get(key), reference=references[key])
        if "barrier" in tasks and key == "modified":
            approximations[key] = solve_barrier(models[key], barrier, starts.get(key), reference=references[key])
    return Study(models, references, approximations)


# Build one comparison row per available problem and method.
def summary(study):
    rows = []
    for key in PROBLEM_NAMES:
        if key not in study.references:
            continue
        model, exact = study.problems[key], study.references[key]
        inequality, equality = (violations(*model.constraints(), exact.best_point)
                                if exact.best_point is not None else (None, None))
        row = dict(problem=key, method="extreme", status=exact.status, point=exact.best_point,
                   objective=exact.value, objective_error=0.0 if exact.value is not None else None,
                   solution_error=0.0 if exact.value is not None and not exact.multiple_optima else None,
                   inequality_violation=inequality, equality_residual=equality,
                   candidates=len(exact.bases),
                   nonsingular_bases=sum(basis.rank == len(exact.independent_rows)
                                         and basis.det_sign != 0 for basis in exact.bases),
                   feasible_bases=exact.feasible_bases, canonical_points=len(exact.canonical_points),
                   mapped_points=len(exact.points), vertices=len(exact.vertices),
                   outer_iterations=None, inner_iterations=None, function_evaluations=None,
                   gradient_evaluations=None, elapsed_seconds=exact.elapsed_seconds, detail=exact.detail)
        rows.append(row)
        if key not in study.approximations:
            continue
        # Point error is meaningful when the reference solution is unique. Objective error
        # is still useful at a tied optimum.
        run = study.approximations[key]
        final = run.final
        rows.append(dict(row, method="barrier" if key == "modified" else "exterior",
                         status=run.status, point=final.point if final else None,
                         objective=final.value if final else None,
                         objective_error=abs(final.value - exact.value) if final and exact.value is not None else None,
                         solution_error=float(np.linalg.norm(np.subtract(final.point, exact.best_point)))
                         if final and exact.value is not None and not exact.multiple_optima else None,
                         inequality_violation=final.inequality_violation if final else None,
                         equality_residual=final.equality_violation if final else None,
                         candidates=None, nonsingular_bases=None, feasible_bases=None, canonical_points=None,
                         mapped_points=None, vertices=None, outer_iterations=len(run.history),
                         inner_iterations=sum(stage.inner.iterations for stage in run.history),
                         function_evaluations=sum(stage.inner.counts.function_evaluations for stage in run.history),
                         gradient_evaluations=sum(stage.inner.counts.gradient_evaluations for stage in run.history),
                         elapsed_seconds=run.elapsed_seconds, detail=run.detail))
    return rows


# Flatten outer-stage results with inner solver counts for the displayed history.
def stage_rows(run):
    records = []
    for stage in run.history:
        record = {key: value for key, value in vars(stage).items() if key != "inner"}
        record.update(inner_status=stage.inner.status, inner_detail=stage.inner.detail, method=run.settings.method,
                      line_search="armijo",
                      gradient_norm=stage.inner.history[-1].gradient_norm, inner_iterations=stage.inner.iterations,
                      elapsed_seconds=stage.inner.elapsed_seconds, **asdict(stage.inner.counts))
        records.append(record)
    return records


def verify_against_highs(study):
    """Use HiGHS as an independent check of the enumerated references."""
    checks = []
    for key, result in study.references.items():
        model = study.problems[key]
        G, h, E, f = model.constraints()
        # All original sign restrictions are already in G and h. Free SciPy bounds avoid
        # imposing a second set of restrictions.
        reference = linprog(model.objective_for_minimization, A_ub=G, b_ub=h,
                            A_eq=E, b_eq=f, bounds=[(None, None)] * model.c.size, method="highs")
        status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(reference.status, "inconclusive")
        value = float(model.c @ reference.x) if reference.success else None
        match = status == result.status
        if status == "optimal" and result.value is not None:
            match = match and math.isclose(value, result.value, rel_tol=1e-8, abs_tol=1e-9)
        checks.append(dict(problem=key, enumeration=result.status, highs=status, objective=value,
                           point=tuple(reference.x) if reference.success else None, match=match))
    return checks


# Compare penalty and barrier schedules with the same model and reference objective.
def sensitivity(study):
    rows = []

    def record(key, settings, run):
        final = run.final
        return dict(problem=key, coefficient=settings.coefficient, factor=settings.factor,
                    status=run.status, objective_error=abs(final.value - study.references[key].value)
                    if final else None, inequality_violation=final.inequality_violation if final else None,
                    equality_residual=final.equality_violation if final else None,
                    minimum_slack=final.minimum_slack if final else None,
                    condition=final.condition if final else None, outer_iterations=len(run.history),
                    inner_iterations=sum(stage.inner.iterations for stage in run.history),
                    function_evaluations=sum(stage.inner.counts.function_evaluations for stage in run.history))

    for key, reference in study.references.items():
        if reference.status != "optimal":
            continue
        model = study.problems[key]
        if key == "modified":
            for factor in (0.1, 0.25, 0.5):
                settings = replace(BARRIER_DEFAULT, factor=factor)
                rows.append(record(key, settings, solve_barrier(model, settings, reference=reference)))
        else:
            for initial in (0.1, 1, 10):
                for factor in (2, 5, 10):
                    settings = replace(EXTERIOR_DEFAULT, coefficient=initial, factor=factor)
                    rows.append(record(key, settings, solve_exterior(model, settings, reference=reference)))
    return rows


# Keep individual solver times and report their median across repeated studies.
def timing_repeats(problem, repeats):
    times = {}
    for _ in range(repeats):
        for row in summary(run_study(problem)):
            times.setdefault((row["problem"], row["method"]), []).append(row["elapsed_seconds"])
    return [dict(problem=key, method=method, repeats=repeats, median_seconds=median(values), samples=values)
            for (key, method), values in times.items()]


# Convert NumPy data to ordinary Python values for portable serialization.
def _portable(value):
    if isinstance(value, np.ndarray):
        return _portable(value.tolist())
    if isinstance(value, np.generic):
        return _portable(value.item())
    # Use null for unavailable diagnostics so JSON remains valid.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_portable(item) for item in value]
    return value


# Save the inputs, evidence, numerical histories and plots for a reproducible study.
def export_study(study, directory, *, additional=None):
    # Load plotting lazily. Chart helpers consume the same study summary defined in this
    # module.
    from .charts import available_figures

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    table = summary(study)
    forms = {}
    for key, problem in study.problems.items():
        label = "W" if key == "dual" else "Z"
        forms[key] = {"general": problem.format(label), "symmetrical": symmetrical(problem).format(label),
                      "canonical": canonical(problem).format(label)}
        for form, description in forms[key].items():
            (root / f"{key}_{form}.txt").write_text(description + "\n", encoding="utf-8")
    write_csv(root / "summary.csv", _portable(table))
    for key, result in study.references.items():
        write_csv(root / f"{key}_bases.csv", _portable([dict(basis=i, **asdict(basis))
                                                        for i, basis in enumerate(result.bases, 1)]))
        write_csv(root / f"{key}_points.csv", _portable([asdict(point) for point in result.points]))
    for key, run in study.approximations.items():
        write_csv(root / f"{key}_stages.csv", _portable(stage_rows(run)))
        records = []
        # Flatten inner iterations so each CSV row identifies its stage and includes
        # evaluation counts.
        for stage in run.history:
            for iteration, row in enumerate(stage.inner.history):
                stats = asdict(row)
                counts = stats.pop("counts")
                records.append(dict(stage=stage.iteration, iteration=iteration, **stats, **counts))
        write_csv(root / f"{key}_inner.csv", _portable(records))
    for name, rows in (additional or {}).items():
        write_csv(root / f"{name}.csv", _portable(rows))
    primary, secondary = study.approximations.get("primal"), study.approximations.get("dual")
    exterior_gap = abs(primary.final.value - secondary.final.value) if (
        primary and secondary and primary.final and secondary.final) else None
    data = dict(models={key: asdict(model) for key, model in study.problems.items()}, forms=forms,
                summary=table, references={k: asdict(v) for k, v in study.references.items()},
                approximations={k: dict(asdict(v), line_search="armijo") for k, v in study.approximations.items()},
                exact_duality=asdict(study.duality) if study.duality else None,
                exterior_gap=exterior_gap, **(additional or {}))
    write_json(root / "study.json", _portable(data))
    for label, factory in available_figures(study, additional).items():
        figure = factory()
        path = root / "figures" / f"{label}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
        figure.clear()
    return root

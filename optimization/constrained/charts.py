# Plot the geometry, convergence, sensitivity and solver work of a constrained study.

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from .model import matrix_rank
from .study import METHOD_NAMES, PROBLEM_NAMES, summary


TEAL = "#0e7367"
BLUE = "#2667b1"
AMBER = "#a74b16"
INK = "#162338"
GRID = "#dce6ee"
COLORS = (TEAL, BLUE, AMBER)


def _figure(title, size=(9.0, 5.4)):
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    figure.suptitle(title, x=0.07, ha="left", fontsize=15, color=INK, fontweight="bold")
    return figure


def _style(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(color=GRID, alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# Mask nonfinite measurements and restrict logarithmic axes to positive values.
def _trace(ax, x, y, label, color, log=False):
    values = np.asarray(y, dtype=float)
    mask = np.isfinite(values)
    if log:
        mask &= values > 0
    values = np.where(mask, values, np.nan)
    ax.plot(x, values, color=color, marker="o", markersize=3.5, linewidth=1.6, label=label)
    if log and mask.any():
        ax.set_yscale("log")


# Draw the feasible set and objective levels in a two-dimensional coordinate plane.
def _geometry_2d(study, key, figure, origin, lift, axes, caption):
    model, ref = study.problems[key], study.references[key]
    ax = figure.subplots()
    vertices = np.array([point.coordinates for point in ref.vertices], dtype=float).reshape(-1, model.c.size)
    projected = vertices[:, axes]
    run = study.approximations.get(key)
    path = np.array([stage.point for stage in run.history])[:, axes] if run and run.history else np.empty((0, 2))
    bounds = np.vstack((projected, path))
    if not len(bounds):
        bounds = np.array([[-1, -1], [1, 1]])
    x_min, y_min = bounds.min(axis=0)
    x_max, y_max = bounds.max(axis=0)
    x_pad = max((x_max - x_min) * 0.13, 0.4)
    y_pad = max((y_max - y_min) * 0.13, 0.4)
    x_limits = x_min - x_pad, x_max + x_pad
    y_limits = y_min - y_pad, y_max + y_pad
    X, Y = np.meshgrid(np.linspace(*x_limits, 220), np.linspace(*y_limits, 220))
    G, h, _, _ = model.constraints()
    # Substitute x = origin + lift @ z to express the original inequalities in plotted
    # coordinates.
    reduced, rhs = G @ lift, h - G @ origin
    plane = np.stack((X, Y), axis=-1)
    feasible = np.all(plane @ reduced.T <= rhs + 1e-10, axis=-1)
    # Use a vertex hull for a bounded full-area region. A sampled mask also covers unbounded
    # views in the plot window.
    if len(projected) >= 3 and matrix_rank(projected - projected[0]) == 2 and not ref.recession_rays:
        polygon = projected[ConvexHull(projected).vertices]
        ax.fill(*polygon.T, color=TEAL, alpha=0.18, label="Feasible region")
    elif feasible.any():
        ax.contourf(X, Y, feasible.astype(float), levels=[0.5, 1.5], colors=[TEAL], alpha=0.18)
    for row, bound in zip(reduced, rhs):
        if not np.any(row):
            continue
        if abs(row[1]) >= abs(row[0]):
            ax.plot(x_limits, (bound - row[0] * np.array(x_limits)) / row[1],
                    color="#8295a7", linewidth=1.0, alpha=0.85)
        else:
            ax.plot((bound - row[1] * np.array(y_limits)) / row[0], y_limits,
                    color="#8295a7", linewidth=1.0, alpha=0.85)
    c = model.c @ lift
    if np.any(c):
        objective = X * c[0] + Y * c[1] + model.c @ origin
        contours = ax.contour(X, Y, objective, levels=7, colors=[BLUE], linewidths=0.65,
                              linestyles="dotted", alpha=0.7)
        ax.clabel(contours, inline=True, fontsize=8, fmt="%.3g")
    if len(projected):
        ax.scatter(*projected.T, color=TEAL, s=31, label="Original-space vertices", zorder=3)
    if ref.value is not None:
        best = np.asarray(ref.best_point)
        ax.scatter(*best[list(axes)], color=INK, marker="*", s=145, label=f"Best objective {ref.value:.6g}", zorder=4)
        values = ", ".join(f"{n}={v:.4g}" for n, v in zip(model.names, best))
        ax.annotate(values, best[list(axes)], xytext=(7, -13), textcoords="offset points", color=INK, fontsize=8)
    if len(path):
        ax.plot(*path.T, color=AMBER, linewidth=1.4, marker="o", markersize=3,
                label="Outer approximations (plotted coordinates)")
    ax.set(xlim=x_limits, ylim=y_limits, title=caption)
    _style(ax, model.names[axes[0]], model.names[axes[1]])
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=8, loc="best")


# Choose a two-dimensional slice or a three-dimensional view based on the model's equality
# rank.
def geometry_figure(study, key):
    model, ref = study.problems[key], study.references[key]
    suffix = " (unbounded region)" if ref.recession_rays else ""
    figure = _figure(f"{PROBLEM_NAMES[key]} feasible geometry{suffix}")
    _, _, E, f = model.constraints()
    if model.c.size == 2 and not matrix_rank(E):
        _geometry_2d(study, key, figure, np.zeros(2), np.eye(2), (0, 1), "Objective contours in blue")
    # Eliminate the coordinate with the largest coefficient in an equality so the remaining
    # axes stay numerically useful.
    elif model.c.size == 3 and matrix_rank(E) == 1:
        row_index = np.argmax(np.max(np.abs(E), axis=1))
        row = E[row_index]
        eliminated = 2 - int(np.argmax(np.abs(row[::-1])))
        axes = tuple(i for i in range(3) if i != eliminated)
        origin = np.zeros(3)
        origin[eliminated] = f[row_index] / row[eliminated]
        lift = np.eye(3)[:, axes].copy()
        lift[eliminated] = -row[list(axes)] / row[eliminated]
        _geometry_2d(study, key, figure, origin, lift, axes,
                     f"{model.names[eliminated]} eliminated using equality · objective contours in blue")
    elif model.c.size == 3:
        ax = figure.add_subplot(projection="3d")
        vertices = np.array([p.coordinates for p in ref.vertices], dtype=float).reshape(-1, 3)
        if len(vertices) >= 4 and matrix_rank(vertices - vertices[0]) == 3 and not ref.recession_rays:
            hull = ConvexHull(vertices)
            ax.add_collection3d(Poly3DCollection(vertices[hull.simplices], facecolor=TEAL,
                                                  edgecolor=TEAL, alpha=0.13))
        if len(vertices):
            ax.scatter(*vertices.T, color=TEAL, s=25, label="Original-space vertices")
        if ref.value is not None:
            ax.scatter(*ref.best_point, color=INK, marker="*", s=110, label=f"Best objective {ref.value:.6g}")
        run = study.approximations.get(key)
        if run and run.history:
            steps = np.array([stage.point for stage in run.history])
            label = "Interior iterates" if key == "modified" else "Exterior approximations"
            ax.plot(*steps.T, color=AMBER, marker="o", markersize=3, label=label)
        ax.set(xlabel=model.names[0], ylabel=model.names[1], zlabel=model.names[2])
        ax.view_init(elev=25, azim=-56)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
    else:
        ax = figure.subplots()
        ax.text(0.5, 0.5, "Select a model with two or three original variables.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    return figure


# Compare the original objective at the genuine vertices found by enumeration.
def extreme_figure(study):
    figure = _figure("Objective values at genuine vertices", (9.5, 4.3))
    keys = [key for key, result in study.references.items() if result.vertices]
    axes = figure.subplots(1, len(keys), squeeze=False)[0]
    for ax, key, color in zip(axes, keys, COLORS):
        ref = study.references[key]
        vertices = sorted(ref.vertices, key=lambda p: p.value)
        ax.bar(range(1, len(vertices) + 1), [point.value for point in vertices], color=color)
        if ref.value is not None:
            ax.axhline(ref.value, color=INK, linestyle="--", linewidth=1.0)
        ax.set_title(PROBLEM_NAMES[key])
        ax.set_xticks(range(1, len(vertices) + 1))
        _style(ax, "Vertex, sorted by objective", "Objective")
    return figure


# Compare penalty progress for the original primal and dual.
def exterior_figure(study):
    figure = _figure("Quadratic exterior penalty", (10.3, 7.1))
    axes = figure.subplots(2, 3).ravel()
    for ax, ylabel in zip(axes, ("Coefficient R", "Original objective", "Max constraint residual",
                                 "Weighted penalty R P(x)", "Absolute objective error", "Inner gradient norm")):
        _style(ax, "Inner iteration across stages" if ax == axes[-1] else "Outer iteration", ylabel)
    for key, color in zip(("primal", "dual"), COLORS):
        run = study.approximations.get(key)
        if not run or not run.history:
            continue
        target = study.references[key].value
        outer = [stage.iteration for stage in run.history]
        label = PROBLEM_NAMES[key]
        for ax, values, log in zip(axes[:5], (
            [stage.coefficient for stage in run.history],
            [stage.value for stage in run.history],
            [max(stage.inequality_violation, stage.equality_violation) for stage in run.history],
            [stage.weighted_term for stage in run.history],
            [abs(stage.value - target) for stage in run.history],
        ), (True, False, True, True, True)):
            _trace(ax, outer, values, label, color, log)
        # Show the inner gradient sequence across stages separately from the outer iteration
        # metrics.
        gradients = [row.gradient_norm for stage in run.history for row in stage.inner.history]
        _trace(axes[-1], range(1, len(gradients) + 1), gradients, label, color, True)
        axes[1].axhline(target, color=color, linestyle=":", linewidth=0.9)
    axes[0].legend(fontsize=8)
    return figure


# Track the coefficient, accuracy and strict feasibility for the modified primal.
def barrier_figure(study):
    figure = _figure("Logarithmic interior barrier", (9.5, 6.5))
    axes = figure.subplots(2, 2).ravel()
    run = study.approximations["modified"]
    target = study.references["modified"].value
    outer = [stage.iteration for stage in run.history]
    for ax, title, values, log in zip(axes, ("Coefficient μ", "Original objective",
                                          "Minimum slack of accepted iterates", "Absolute objective error"), (
        [stage.coefficient for stage in run.history],
        [stage.value for stage in run.history],
        [stage.minimum_accepted_slack for stage in run.history],
        [abs(stage.value - target) for stage in run.history],
    ), (True, False, True, True)):
        _style(ax, "Outer iteration", title)
        _trace(ax, outer, values, PROBLEM_NAMES["modified"], TEAL, log)
    axes[1].axhline(target, color=INK, linestyle=":", linewidth=1.0, label=f"Reference {target:.6g}")
    axes[1].legend(fontsize=8)
    return figure


# Prefer timing medians when the experiment recorded repeated solver calls.
def timing_figure(study, timings):
    figure = _figure("Solver times by problem and method", (8.8, 4.8))
    ax = figure.subplots()
    rows = summary(study)
    median = {(r["problem"], r["method"]): r["median_seconds"] for r in timings}
    labels = [PROBLEM_NAMES[row["problem"]] + "\n" + METHOD_NAMES[row["method"]] for row in rows]
    values = [1e3 * median.get((r["problem"], r["method"]), r["elapsed_seconds"]) for r in rows]
    palette = dict(zip(METHOD_NAMES, COLORS))
    ax.bar(range(len(labels)), values, color=[palette[row["method"]] for row in rows], width=0.63)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    _style(ax, "", "Median per solver (ms)" if median else "Measured per solver (ms)")
    return figure


# Compare objective errors across schedules and mark runs that stopped early.
def sensitivity_figure(rows):
    figure = _figure("Sensitivity to the coefficient schedule", (10, 4.5))
    axes = figure.subplots(1, 3, squeeze=False)[0]
    for ax, (key, name) in zip(axes, PROBLEM_NAMES.items()):
        selected = [row for row in rows if row["problem"] == key]
        for i, initial in enumerate(sorted(set(row["coefficient"] for row in selected))):
            group = sorted((row for row in selected if row["coefficient"] == initial), key=lambda r: r["factor"])
            _trace(ax, [r["factor"] for r in group], [r["objective_error"] for r in group],
                   f"Start {initial:g}", COLORS[i], True)
            stopped = [r for r in group if r["status"] != "converged" and
                       r["objective_error"] is not None and r["objective_error"] > 0]
            if stopped:
                ax.scatter([r["factor"] for r in stopped], [r["objective_error"] for r in stopped],
                           marker="x", s=56, color=INK, zorder=4)
        ax.set_title(name)
        _style(ax, "Growth / reduction factor", "Absolute objective error")
        if selected:
            ax.legend(fontsize=8)
    figure.supxlabel("× indicates a run that did not meet its stopping tolerances", fontsize=9, color=INK)
    return figure


# Register lazy figure builders only for the data available in this study.
def available_figures(study, additional=None):
    extra = additional or {}
    figures = {}
    for key in ("primal", "modified"):
        result = study.references.get(key)
        if result and result.best_point is not None:
            figures[f"{key}_geometry"] = lambda key=key: geometry_figure(study, key)
    if any(result.vertices for result in study.references.values()):
        figures["vertex_objectives"] = lambda: extreme_figure(study)
    if any(study.approximations[key].history for key in ("primal", "dual") if key in study.approximations):
        figures["exterior_convergence"] = lambda: exterior_figure(study)
    if "modified" in study.approximations and study.approximations["modified"].history:
        figures["barrier_convergence"] = lambda: barrier_figure(study)
    if study.references:
        figures["solver_times"] = lambda: timing_figure(study, extra.get("timing", []))
    if extra.get("sensitivity"):
        figures["sensitivity"] = lambda: sensitivity_figure(extra["sensitivity"])
    return figures

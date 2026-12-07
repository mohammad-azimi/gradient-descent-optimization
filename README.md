# Optimization Lab

Optimization Lab supports unconstrained minimization and three constrained optimization practicals. Compare gradient descent, Newton, BFGS and Broyden on the original course objectives, or edit and solve a linear program in the same Tkinter desktop app. The command-line and desktop experiments share the numerical code.

This project uses the Group 1 parameters from the Methods of Optimization and Decision Making assignment at Peter the Great St. Petersburg Polytechnic University. The [comparative report](report/Gradient_Descent_Group1_Report.docx) explains the mathematics and results. The [presentation notes](presentation_comparison.md) include the live walkthrough and answers to common questions.

![Optimization Lab showing the convergence of Newton and Broyden for the exponential objective with c set to zero](docs/optimization_lab.png)

## Run on Windows

Open CMD in the repository root. For a new installation, use Python 3.11 or newer.

```cmd
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch with the existing environment or double-click `launch_optimizer_gui.cmd`. The desktop app uses the Tk component of Python.

```cmd
.venv\Scripts\python.exe run_gui.py
```

## Linear programming practicals

Open **Linear programming** from the app header. Edit the objective, coefficients, relations, right-hand sides and variable signs on the left. **Forms** shows the general, symmetrical and canonical models, the dual of the original model and its canonical form. **Run all tasks** computes both original references, both exterior penalty runs and the modified-primal barrier run.

| Task | Models solved | Desktop evidence |
| --- | --- | --- |
| 1. Feasible extreme points | Original primal and its original-form dual | Each column combination, determinant, row-scaled condition number, basic solution, original-space vertices and complementary slackness |
| 2. Quadratic exterior penalty | The same original primal and dual | Separate inequality and equality residuals, penalty schedule, auxiliary objective, inner work and convergence |
| 3. Logarithmic interior barrier | Modified primal with the equality rows removed | Phase I starting point, minimum accepted slack, barrier schedule and comparison with a separate extreme-points reference |

The canonical converter splits each free variable, negates each nonpositive variable and adds slack or surplus columns to inequalities. It retains original equality rows. Symmetrical form uses only ≤ inequalities and nonnegative variables for either objective sense. The dual constructor transposes the original coefficient matrix and derives signs and constraint relations from the original primal.

The reference solver enumerates each independent-row basis using `itertools.combinations`. It checks the raw determinant with `numpy.linalg.slogdet` and solves each nonsingular row-scaled square system with `numpy.linalg.solve`. This directly computes the basic vector. Feasibility checks include nonnegativity and the full equality residual. The rank of the active original constraints distinguishes original vertices from extra mapped points introduced by free-variable splitting. A normalized recession problem checks for directions that improve the objective. The solver reports numerical uncertainty if a rank, basis or residual check is inconclusive.

The exterior method minimizes the signed original objective plus `R P(x)`, where `P` is the sum of squared positive inequality violations and squared equality residuals. The barrier method minimizes the signed objective minus `mu sum(log(slack))`. The two methods reuse the BFGS search directions and update logic. A shared Armijo step rule allows short steps, and the barrier caps each step at 99% of the distance to the first boundary along the direction. The default BFGS setting converged on both sample inputs, including the sample with a nonunique modified optimum. Broyden is available for both methods. The barrier also offers Newton.

![Linear programming comparison for the three course tasks](docs/linear_programming_comparison.png)

### Reproduce the constrained results

Run from the repository root in Windows CMD.

```cmd
set "LP_RUN=%TEMP%\optimization-lp-%RANDOM%-%RANDOM%"
.venv\Scripts\python.exe run_constrained.py --sensitivity --timing-repeats 9 --output "%LP_RUN%"
.venv\Scripts\python.exe run_constrained.py --problem examples\linear_program_edited.json --output "%LP_RUN%-edited"
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

[Measured summary](constrained_results/summary.csv) and [independent HiGHS cross-check](constrained_results/independent_reference.csv) cover the default model. The original primal and dual references both give objective 29 and a zero duality gap. The inequality-only model has reference objective 94/3. The exterior approximations are 29.0000003375 and 28.9999993400. The final barrier objective is approximately 31.3333330333 with strictly positive slack. All approximate runs meet the configured tolerance. The [English demonstration script](presentation_constrained.md) includes questions and answers for the three tasks.

To rebuild the English Word report using a saved run, use `build_constrained_report.py --results` with that run directory.

**Export results** writes the model forms, basis decisions, reconstructed points, outer and inner histories, comparison CSV and JSON, and PNG figures. The CLI can also export the coefficient sensitivity grid and timing medians. An exterior solution may still violate a constraint within tolerance. The barrier's `m × mu` gap estimate assumes a sufficiently stationary auxiliary solution. Enumeration grows as a binomial coefficient and is suited to small models. The desktop editor has three variables and four constraint rows. The model and enumeration code accept larger arrays, subject to the computational cost of enumeration.

## Desktop experiments

Set the starting point, gradient tolerance and iteration limit. Choose a pair or select individual methods with **Choose**. **Advanced settings** contains the line search settings, matrix safeguards, Broyden parameter, adaptive comparison and timing repetitions.

| Tab | What it shows |
| --- | --- |
| **Overview** | Termination status, final value and gradient norm, accepted updates, evaluation counts and solver time. Select a row for the last point and stop details. |
| **Iterations** | Two sequences aligned from the initial point. Select a row for the search direction, gradient norm and update details. |
| **Trajectories** | Search paths over objective contours. Use the selector for one path and the toolbar to zoom, pan or save the plot. |
| **Convergence** | Objective value, gradient norm, distance to the reference or step length, and step size. |
| **Work** | Operation counts or median solver time. |

**Export session** saves the inputs, summary, full histories, timing samples and three PNG charts in a new folder. Press **F11** for full screen or **Ctrl+Enter** to run.

### Repeat the live Newton and Broyden demonstration

1. Click **Load C=0 demo**. The form selects F1 from `(0, 0)`, sets `c=0` and `Gradient tolerance=0.01`, and selects **Newton vs Broyden (Golden)** with the default Broyden parameter `0.5`.
2. Click **Run experiment**. In **Overview**, the independent reference value is about `0.651358879` at `(0.5, -0.195899)`.
3. Open **Iterations** for both paths from iteration 0 and **Convergence** for the gradient norms. Use **Work** to compare Hessian evaluations.

| Method | Accepted updates | Final gradient norm | Objective evaluations | Hessian evaluations |
| --- | ---: | ---: | ---: | ---: |
| Newton solve with Golden Section | 2 | 5.097e-6 | 107 | 2 |
| Broyden with Golden Section | 2 | 7.498e-3 | 107 | 0 |

With `c=0` the exponential depends only on `y`. The reference follows from `x=0.5` and `4y - exp(-y) + 2 = 0`. Both methods meet the same gradient threshold. Newton reaches a smaller residual in this run.

For a second demonstration, click **Reset**, choose **BFGS pair** and start at **0, 10**. On F1 the unit-step run stops on a nonfinite trial after three accepted updates. Golden Section converges in five.

## Objectives and method configurations

The form exposes the six coefficients of `F1 = ax² + by² + exp(-cx - dy) + kx + my` and `F2 = ax² + by² + cos(cx + dy) + kx + my`. The assignment defaults are `(a, b, c, d, k, m) = (1, 2, 1, 1, -1, 2)`. Both default objectives are strongly convex, with minimum values about `0.022268228` and `0.25`. With edited coefficients the app shows a reference only when it verifies a global curvature bound and solves the stationarity equation.

| Method keys | Search direction | Step rule |
| --- | --- | --- |
| `division` | Negative gradient | Sufficient decrease with step division |
| `golden` | Negative gradient | Original Golden Section on the open interval (0, 1) |
| `newton_inverse_fixed`, `newton_inverse_golden` | Explicit inverse of the analytical Hessian | Unit, closed Golden Section |
| `newton_solve_fixed`, `newton_solve_golden` | Linear solve with the analytical Hessian | Unit, closed Golden Section |
| `bfgs_fixed`, `bfgs_golden` | Linear solve with a BFGS Hessian approximation | Unit, closed Golden Section |
| `broyden_fixed`, `broyden_golden` | Linear solve with a restricted Broyden Hessian approximation | Unit, closed Golden Section |

**Converged** means the gradient norm is strictly below the chosen tolerance, which defaults to `1e-6`. The outer iteration limit and the scalar line search tolerance are independent. The closed Golden Section range defaults to `[1e-8, 1]`, with both endpoints evaluated. The unit-step configurations always use `alpha=1`.

In Hessian notation, Broyden parameter zero gives BFGS and one gives DFP. The tested intermediate variant uses `phi=0.5`. Its extra rank-one term preserves the secant condition. The separate adaptive comparison varies the parameter over `[0.1, 0.9]` from the relative secant mismatch. The mathematical reference is Nocedal and Wright, *Numerical Optimization*, second edition, §6.3. [Textbook](https://doi.org/10.1007/978-0-387-40065-5)

## Published results

The comparison crosses ten configurations with two objectives and three starting points, `(0, 0)`, `(0, 10)` and `(10, 0)`. **58 of 60** primary runs converged. All four Newton configurations converged on all six cases. The two stops came from unit-step BFGS and Broyden on F1 from `(0, 10)`. With Golden Section both converged in five updates.

For F1 from `(10, 0)`, Newton with a linear solve uses four unit steps and five objective evaluations. The same direction with Golden Section takes three steps and 160 evaluations. In 12 extra adaptive Broyden runs, the iteration count improved in one matched converged case, worsened in one, and stayed the same in the other matched converged cases.

| File | Contents |
| --- | --- |
| [Summary](comparison_results/summary.csv) | Outcomes, evaluation counts, timing medians and errors for the 60 primary runs |
| [Adaptive comparison](comparison_results/adaptive_comparison.csv) | Matched constant and adaptive Broyden trials |
| [Histories](comparison_results/histories) | Every accepted point and its gradient, step and diagnostics |
| [Figures](comparison_results/figures) | Trajectories, convergence, cost and the Newton quadratic model |
| [Validation](comparison_results/validation.json) | Independent reference, scalar line search and Newton direction checks |
| [Original gradient descent study](docs/first_order_baseline.md) | First-order formulas, experiment settings, numerical accounting and reproduction commands |

The recorded timings are medians of 31 repetitions per case after a warm-up. Solver timings include diagnostics and depend on the machine.

## Validate and reproduce

Run the tests and check the two archived datasets from the repository root.

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe validate.py --check-only
.venv\Scripts\python.exe validate_comparison.py --check-only
```

To reproduce all 72 histories and rebuild the comparative Word report, write the new experiment into a temporary folder.

```cmd
set "GD_RUN=%TEMP%\gradient-comparison-%RANDOM%-%RANDOM%"
.venv\Scripts\python.exe run_comparison.py --output "%GD_RUN%"
.venv\Scripts\python.exe validate_comparison.py --results "%GD_RUN%"
.venv\Scripts\python.exe build_report.py --comparison "%GD_RUN%" --output "%GD_RUN%\Gradient_Descent_Group1_Report.docx"
start "" "%GD_RUN%\Gradient_Descent_Group1_Report.docx"
```

To print each iterate for one method, run the following. See `run_comparison.py --help` for tolerance, starting-point, interval and repeat options.

```cmd
set "GD_TRACE=%TEMP%\gd-newton-demo-%RANDOM%-%RANDOM%"
.venv\Scripts\python.exe run_comparison.py --function f1 --method newton_solve_fixed --x0 0 10 --show-iterates --no-plots --benchmark-repeats 3 --output "%GD_TRACE%"
```

## Reuse the solver

```python
from optimization import OBJECTIVES, OptimizationSettings, minimize

settings = OptimizationSettings(initial_point=(0, 10), tolerance=1e-6)
run = minimize(OBJECTIVES["f1"], "bfgs_golden", settings)
print(run.status, run.history[-1].point, run.counts)
```

`minimize` accepts a finite, nonempty initial vector and an objective with `key`, `value(point)` and `gradient(point)`. Newton also takes a `hessian(point)` callable. An optional `change(point, displacement, gradient)` supplies a numerically stable objective increment. The desktop and example plots use two coordinates.

| Entry point | Purpose |
| --- | --- |
| `run_gui.py` | Tkinter desktop app and session export |
| `run_constrained.py` | Linear-programming benchmarks, HiGHS cross-check, CSV/JSON and PNG exports |
| `optimization/constrained/model.py` and `extreme_points.py` | LP forms, dual construction, bases and recession directions |
| `optimization/constrained/penalty.py` | Exterior and interior objectives, strict feasibility and outer iterations |
| `run_comparison.py` and `validate_comparison.py` | Comparative experiments and export validation |
| `run_experiments.py` and `validate.py` | Original first-order experiments and validation |
| `build_report.py` | Word reports. Pass `--comparison` to build the full report. |
| `optimization/minimizer.py` | Shared solver interface, method registry and operation counters |

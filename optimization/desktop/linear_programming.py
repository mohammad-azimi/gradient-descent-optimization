# Present the original LP, equivalent forms and numerical evidence from the three
# constrained tasks.

from dataclasses import fields, replace
from datetime import datetime
import math
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

from ..constrained.charts import available_figures
from ..constrained.model import RELATIONS, SIGNS, LinearProgram, canonical, default_problem, dual_of, symmetrical
from ..constrained.penalty import BARRIER_DEFAULT, EXTERIOR_DEFAULT
from ..constrained.study import METHOD_NAMES, PROBLEM_NAMES, TASKS, export_study, run_study, stage_rows, summary
from .app import make_table, number, parse, status_name
from . import theme


FORMS = ("General", "Symmetrical", "Canonical", "Original dual", "Dual canonical", "Modified primal")
PROBLEMS = {value: key for key, value in PROBLEM_NAMES.items()}
PLOTS = {
    "primal_geometry": "Original primal geometry",
    "modified_geometry": "Modified primal geometry",
    "vertex_objectives": "Objectives at vertices",
    "exterior_convergence": "Exterior convergence",
    "barrier_convergence": "Barrier convergence",
    "solver_times": "Solver times",
}
SETTINGS_LABELS = {
    "coefficient": "Initial coefficient",
    "factor": "Growth / reduction factor",
    "outer_tolerance": "Outer accuracy",
    "feasibility_tolerance": "Feasibility tolerance",
    "inner_tolerance": "Inner gradient tolerance",
    "max_outer": "Maximum outer stages",
    "max_inner": "Maximum inner iterations",
    "method": "Inner solver",
    "line_reduction": "Step reduction",
    "armijo": "Armijo coefficient",
    "max_backtracks": "Maximum step reductions",
}


# Map visible labels to predictable internal column identifiers.
def _columns(*labels):
    return [(f"c{i}", label, width, align) for i, (label, width, align) in enumerate(labels)]


# Use a read-only monospace panel so equations and matrix columns stay aligned.
def _text_panel(parent, height=None):
    pane = ttk.Frame(parent)
    text = tk.Text(pane, wrap="none", font="TkFixedFont", state="disabled", padx=12, pady=10,
                   bg=theme.PAPER, fg=theme.INK, borderwidth=0, highlightthickness=1,
                   highlightbackground=theme.BORDER, **({"height": height} if height else {}))
    vertical = ttk.Scrollbar(pane, orient="vertical", command=text.yview)
    horizontal = ttk.Scrollbar(pane, orient="horizontal", command=text.xview)
    text.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    pane.columnconfigure(0, weight=1)
    pane.rowconfigure(0, weight=1)
    text.grid(row=0, column=0, sticky="nsew")
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    return pane, text


def _display(text, body):
    text.configure(state="normal")
    text.delete("1.0", "end")
    text.insert("1.0", body)
    text.configure(state="disabled")


def _vector(values, digits=8):
    return "(" + ", ".join(number(value, digits) for value in values) + ")" if values is not None else "-"


# Keep row IDs tied to their table order so the detail view can find the corresponding
# result.
def _reload(tree, rows):
    tree.delete(*tree.get_children())
    for i, row in enumerate(rows):
        tree.insert("", "end", iid=str(i), values=row, tags=("stripe",) if i % 2 else ())
    if tree.get_children():
        tree.selection_set("0")


# Coordinate the editable model, form previews, solver tasks and exports.
class LinearProgrammingWindow:
    def __init__(self, owner):
        self.window = tk.Toplevel(owner)
        self.window.title("Optimization Lab | Linear programming")
        width = min(owner.winfo_screenwidth() - 50, 1380)
        height = min(owner.winfo_screenheight() - 75, 850)
        self.window.geometry(f"{max(990, width)}x{max(680, height)}")
        self.window.minsize(990, 680)
        self.window.configure(background=theme.BASE)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Control-Return>", lambda event: self.start(TASKS))
        self.window.bind("<F11>", self._fullscreen)
        self.window.bind("<Escape>", lambda event: self.window.attributes("-fullscreen", False))
        self.model = None
        self.study = None
        self.queue = SimpleQueue()
        self.revision = 0
        self.busy = False
        self.loading = False
        self.refresh_id = None
        self.poll_id = None
        self.canvas = None
        self.drawn_plot = None
        self.settings = {"exterior": EXTERIOR_DEFAULT, "barrier": BARRIER_DEFAULT}
        self.starts = {}
        self.action_buttons = []
        self.status = tk.StringVar(self.window)
        self.sense = tk.StringVar(self.window)
        self.objective = [tk.StringVar(self.window) for _ in range(3)]
        self.signs = [tk.StringVar(self.window) for _ in range(3)]
        self.A = [[tk.StringVar(self.window) for _ in range(3)] for _ in range(4)]
        self.b = [tk.StringVar(self.window) for _ in range(4)]
        self.relations = [tk.StringVar(self.window) for _ in range(4)]
        self.form = tk.StringVar(self.window, value=FORMS[0])
        self.basis_problem = tk.StringVar(self.window, value=PROBLEM_NAMES["primal"])
        self.exterior_problem = tk.StringVar(self.window, value=PROBLEM_NAMES["primal"])
        self.plot_choice = tk.StringVar(self.window)
        self._layout()
        inputs = [self.sense, *self.objective, *self.signs, *self.b, *self.relations,
                  *(item for row in self.A for item in row)]
        # Use one invalidation callback for every editable coefficient, relation and sign.
        for variable in inputs:
            variable.trace_add("write", self.invalidate)
        self.reset()

    # Give the three tasks and their shared comparison separate tabs in one window.
    def _layout(self):
        header = ttk.Frame(self.window, style="Header.TFrame", padding=(18, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Linear programming", style="Brand.TLabel").pack(side="left")
        self.export_button = ttk.Button(header, text="Export results", style="Header.TButton",
                                        command=self._export, state="disabled")
        self.export_button.pack(side="right", padx=(8, 0))
        run = ttk.Button(header, text="Run all tasks", style="Primary.TButton", command=lambda: self.start(TASKS))
        run.pack(side="right")
        self.action_buttons.append(run)
        footer = ttk.Frame(self.window, style="Footer.TFrame", padding=(14, 6))
        footer.pack(side="bottom", fill="x")
        ttk.Label(footer, textvariable=self.status, style="Footer.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=90)
        self.progress.pack(side="right")
        body = ttk.Frame(self.window, padding=(12, 12, 12, 8))
        body.pack(fill="both", expand=True)
        self._input_form(body)
        self.tabs = ttk.Notebook(body)
        self.tabs.pack(side="left", fill="both", expand=True)
        self.pages = {}
        for key, title in (("forms", "Forms"), ("extreme", "Extreme points"), ("exterior", "Exterior penalty"),
                           ("barrier", "Interior barrier"), ("comparison", "Comparison"), ("plots", "Plots")):
            page = ttk.Frame(self.tabs, padding=10)
            self.pages[key] = page
            self.tabs.add(page, text=title)
        self._forms_tab()
        self._basis_tab()
        self.penalty_widgets = {}
        self._penalty_tab("exterior")
        self._penalty_tab("barrier")
        self._comparison_tab()
        self._plots_tab()
        self.tabs.bind("<<NotebookTabChanged>>", self._plot)

    # Lay out the three-variable, four-constraint course example as an editable coefficient
    # table.
    def _input_form(self, parent):
        panel = ttk.Frame(parent, padding=(0, 0, 13, 0))
        panel.pack(side="left", anchor="n")
        ttk.Label(panel, text="Original problem", style="PageTitle.TLabel").grid(row=0, column=0, columnspan=6, sticky="w")
        ttk.Label(panel, text="Objective", style="Muted.TLabel").grid(row=1, column=0,
                                                                      sticky="w", pady=(13, 2))
        ttk.Combobox(panel, textvariable=self.sense, values=("max", "min"), width=6, state="readonly").grid(
            row=2, column=0, sticky="w")
        for i, name in enumerate(("x1", "x2", "x3")):
            ttk.Label(panel, text=name, style="Muted.TLabel").grid(row=1, column=i + 1, sticky="w")
            ttk.Entry(panel, textvariable=self.objective[i], width=6).grid(row=2, column=i + 1, sticky="ew", padx=(0, 3))
            ttk.Combobox(panel, textvariable=self.signs[i], values=(">= 0", "<= 0", "free"),
                         width=4, state="readonly").grid(row=3, column=i + 1, sticky="ew", padx=(0, 3), pady=(4, 0))
        ttk.Label(panel, text="Sign", style="Muted.TLabel").grid(row=3, column=0, sticky="w")
        ttk.Label(panel, text="Constraints", style="Muted.TLabel").grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(16, 3))
        ttk.Label(panel, text="RHS", style="Muted.TLabel").grid(row=4, column=5, sticky="w")
        for i in range(4):
            ttk.Label(panel, text=f"Row {i+1}", style="Muted.TLabel").grid(row=5 + i, column=0, sticky="w")
            for j in range(3):
                ttk.Entry(panel, textvariable=self.A[i][j], width=6).grid(
                    row=5 + i, column=1 + j, padx=(0, 3), pady=2, sticky="ew")
            ttk.Combobox(panel, textvariable=self.relations[i], values=RELATIONS,
                         width=3, state="readonly").grid(row=5 + i, column=4, padx=(0, 3))
            ttk.Entry(panel, textvariable=self.b[i], width=6).grid(row=5 + i, column=5, sticky="ew")
        ttk.Button(panel, text="Load default example", command=self.reset).grid(
            row=9, column=0, columnspan=6, sticky="ew", pady=(12, 4))
        ttk.Button(panel, text="Generate forms", command=self._refresh_model).grid(
            row=10, column=0, columnspan=6, sticky="ew")

    # Preview the selected representation of the current original problem.
    def _forms_tab(self):
        page = self.pages["forms"]
        select = ttk.Combobox(page, textvariable=self.form, values=FORMS, state="readonly", width=22)
        select.pack(anchor="w", pady=(0, 8))
        select.bind("<<ComboboxSelected>>", self._show_form)
        area, self.form_text = _text_panel(page)
        area.pack(fill="both", expand=True)

    # Show every candidate basis alongside the unique solutions it can generate.
    def _basis_tab(self):
        page = self.pages["extreme"]
        toolbar = ttk.Frame(page)
        toolbar.pack(fill="x", pady=(0, 7))
        select = ttk.Combobox(toolbar, textvariable=self.basis_problem, values=tuple(PROBLEMS),
                              state="readonly", width=20)
        select.pack(side="left")
        select.bind("<<ComboboxSelected>>", self._show_bases)
        self._action(toolbar, "Solve primal and dual", "extreme")
        self.basis_stats = tk.StringVar(self.window)
        ttk.Label(page, textvariable=self.basis_stats, style="Muted.TLabel").pack(fill="x", pady=(0, 6))
        tabs = ttk.Notebook(page)
        tabs.pack(fill="both", expand=True)
        runner = ttk.Frame(tabs)
        points = ttk.Frame(tabs)
        tabs.add(runner, text="Candidate bases")
        tabs.add(points, text="Mapped points")
        area, self.basis_table = make_table(runner, _columns(
            ("#", 40, "e"), ("Basis variables", 170, "w"), ("Determinant", 102, "e"),
            ("Rank", 55, "e"), ("Condition", 92, "e"), ("Status", 170, "w"), ("Objective", 93, "e")), height=8)
        area.pack(fill="both", expand=True)
        detail, self.basis_detail = _text_panel(runner, height=7)
        detail.pack(fill="x", pady=(6, 0))
        self.basis_table.bind("<<TreeviewSelect>>", self._inspect_basis)
        area, self.point_table = make_table(points, _columns(
            ("Original point", 235, "w"), ("Objective", 125, "e"), ("Type", 185, "w"),
            ("Generating bases", 140, "w")), height=9)
        area.pack(fill="both", expand=True)

    def _action(self, pane, label, task):
        button = ttk.Button(pane, text=label, style="Primary.TButton", command=lambda: self.start((task,)))
        button.pack(side="right")
        self.action_buttons.append(button)

    # Use the same stage layout for exterior and barrier runs with method-specific
    # residuals.
    def _penalty_tab(self, key):
        page = self.pages[key]
        controls = ttk.Frame(page)
        controls.pack(fill="x", pady=(0, 7))
        if key == "exterior":
            select = ttk.Combobox(controls, textvariable=self.exterior_problem,
                                  values=(PROBLEM_NAMES["primal"], PROBLEM_NAMES["dual"]), width=20, state="readonly")
            select.pack(side="left")
            select.bind("<<ComboboxSelected>>", lambda event: self._show_penalty("exterior"))
        else:
            ttk.Label(controls, text="Modified primal  |  equality rows removed").pack(side="left")
        self._action(controls, "Solve primal and dual" if key == "exterior" else "Solve modified primal", key)
        ttk.Button(controls, text="Settings", command=lambda: self._settings(key)).pack(side="right", padx=7)
        caption = tk.StringVar(self.window)
        ttk.Label(page, textvariable=caption, style="Muted.TLabel").pack(fill="x", pady=(0, 6))
        area, table = make_table(page, _columns(
            ("Stage", 57, "e"), ("R" if key == "exterior" else "mu", 77, "e"), ("Original objective", 120, "e"),
            ("R P(x)" if key == "exterior" else "Min. slack", 104, "e"),
            ("Max. residual", 102, "e"), ("||grad F||", 78, "e"), ("Inner updates", 100, "e"),
            ("Status", 112, "w")), height=9)
        area.pack(fill="both", expand=True)
        details, text = _text_panel(page, height=7)
        details.pack(fill="x", pady=(6, 0))
        table.bind("<<TreeviewSelect>>", lambda event: self._inspect_stage(key))
        self.penalty_widgets[key] = (caption, table, text)

    # Provide a shared objective and feasibility summary for the original and modified
    # models.
    def _comparison_tab(self):
        page = self.pages["comparison"]
        self.duality_caption = tk.StringVar(self.window)
        ttk.Label(page, textvariable=self.duality_caption, style="Muted.TLabel", wraplength=670,
                  justify="left").pack(fill="x", pady=(0, 8))
        area, self.comparison_table = make_table(page, _columns(
            ("Problem", 130, "w"), ("Method", 123, "w"), ("Status", 99, "w"), ("Objective", 105, "e"),
            ("Abs. error", 94, "e"), ("Max. residual", 108, "e"), ("Effort", 162, "w")), height=8)
        area.pack(fill="both", expand=True)
        detail, self.comparison_detail = _text_panel(page, height=8)
        detail.pack(fill="x", pady=(6, 0))
        self.comparison_table.bind("<<TreeviewSelect>>", self._inspect_comparison)

    def _plots_tab(self):
        page = self.pages["plots"]
        self.plot_select = ttk.Combobox(page, textvariable=self.plot_choice, state="readonly", width=28)
        self.plot_select.pack(anchor="w", pady=(0, 7))
        self.plot_select.bind("<<ComboboxSelected>>", self._plot)
        self.plot_area = ttk.Frame(page)
        self.plot_area.pack(fill="both", expand=True)
        self.plot_empty = ttk.Label(self.plot_area, text="Run an optimization to see its plots.")
        self.plot_empty.pack(pady=25)

    # Convert text coefficients and sign labels into the immutable numerical model.
    def _parse_model(self):
        sign_map = dict(zip((">= 0", "<= 0", "free"), SIGNS))
        return LinearProgram(
            self.sense.get(), [parse(var.get(), float, f"objective c{i+1}") for i, var in enumerate(self.objective)],
            [[parse(var.get(), float, f"A[{i+1},{j+1}]") for j, var in enumerate(row)] for i, row in enumerate(self.A)],
            [parse(var.get(), float, f"right-hand side {i+1}") for i, var in enumerate(self.b)],
            tuple(var.get() for var in self.relations), tuple(sign_map[var.get()] for var in self.signs),
            ("x1", "x2", "x3"),
        )

    def reset(self):
        model = default_problem()
        # Temporarily suppress input callbacks while all default fields are filled.
        self.loading = True
        self.sense.set(model.sense)
        for var, value in zip(self.signs, (">= 0", ">= 0", "free")):
            var.set(value)
        for var, value in zip(self.objective, model.c):
            var.set(number(value))
        for i in range(model.b.size):
            self.relations[i].set(model.relations[i])
            self.b[i].set(number(model.b[i]))
            for var, value in zip(self.A[i], model.A[i]):
                var.set(number(value))
        self.settings = {"exterior": EXTERIOR_DEFAULT, "barrier": BARRIER_DEFAULT}
        self.starts = {}
        self.loading = False
        self.invalidate()
        self._refresh_model()

    # Discard stale results and coalesce multiple input edits into one model refresh.
    def invalidate(self, *_):
        if self.loading:
            return
        self.revision += 1
        self.model = self.study = None
        self._present()
        _display(self.form_text, "Updating mathematical forms...")
        self.status.set("Input changed. Run a task to refresh its results.")
        if self.refresh_id:
            self.window.after_cancel(self.refresh_id)
        self.refresh_id = self.window.after(170, self._refresh_model)

    def _refresh_model(self):
        if self.refresh_id:
            self.window.after_cancel(self.refresh_id)
            self.refresh_id = None
        try:
            if self.model is None:
                self.model = self._parse_model()
            self._show_form()
            return self.model
        except (ValueError, KeyError) as error:
            _display(self.form_text, str(error))
            self.status.set(str(error))
            return None

    # Compute the selected view from the current input snapshot. The barrier preview uses
    # its own model.
    def _show_form(self, *_):
        if self.model is None:
            return
        model, kind = self.model, self.form.get()
        if kind == "General":
            text = model.format()
        elif kind == "Symmetrical":
            text = symmetrical(model).format()
        elif kind == "Canonical":
            text = canonical(model).format()
        elif kind == "Original dual":
            text = dual_of(model).format("W")
        elif kind == "Dual canonical":
            text = canonical(dual_of(model)).format("W")
        else:
            text = model.without_equalities().format()
            text += "\n\nEquality constraints are removed for the interior-barrier task."
        _display(self.form_text, text)

    def start(self, tasks):
        if self.busy:
            return
        model = self._refresh_model()
        if model is None:
            self.tabs.select(self.pages["forms"])
            return
        self.busy = True
        self._buttons()
        self.progress.start(14)
        self.status.set("Solving the current model...")
        revision, previous = self.revision, self.study
        exterior, barrier, starts = self.settings["exterior"], self.settings["barrier"], dict(self.starts)
        queue = self.queue

        # The worker only uses captured inputs. Its queue message includes the revision used
        # to compute the result.
        def worker():
            try:
                payload = run_study(model, tasks, exterior, barrier, starts, previous)
            except Exception as error:
                queue.put((revision, None, str(error), tasks))
            else:
                queue.put((revision, payload, "", tasks))

        Thread(target=worker, daemon=True, name="linear-programming").start()
        self.poll_id = self.window.after(50, self._poll)

    # Accept worker results on the UI thread and check that their input revision is still
    # current.
    def _poll(self):
        self.poll_id = None
        try:
            revision, payload, error, tasks = self.queue.get_nowait()
        except Empty:
            self.poll_id = self.window.after(50, self._poll)
            return
        self.busy = False
        self.progress.stop()
        self.progress.configure(value=0)
        if revision != self.revision:
            self.status.set("Inputs changed during the run. Solve the current model to refresh results.")
        elif error:
            self.status.set(error)
            messagebox.showerror("Linear programming", error, parent=self.window)
        else:
            self.study = payload
            self._present()
            self.tabs.select(self.pages[tasks[0] if len(tasks) == 1 else "comparison"])
            statuses = sorted({row["status"].replace("_", " ") for row in summary(payload)})
            self.status.set("Run finished   |   " + ", ".join(statuses))
        self._buttons()

    def _buttons(self):
        for button in self.action_buttons:
            button.configure(state="disabled" if self.busy else "normal")
        self.export_button.configure(state="normal" if self.study and not self.busy else "disabled")

    def _show_bases(self, *_):
        key = PROBLEMS[self.basis_problem.get()]
        result = self.study.references.get(key) if self.study else None
        if result is None:
            self.basis_stats.set("Solve this problem to inspect its bases.")
            _reload(self.basis_table, ())
            _reload(self.point_table, ())
            _display(self.basis_detail, "")
            return
        names = canonical(self.study.problems[key]).model.names
        self.basis_stats.set(f"{len(result.bases)} candidates    |    {result.feasible_bases} feasible bases    |    "
                             f"{len(result.canonical_points)} unique canonical points    |    {len(result.vertices)} vertices")
        # Show ordinary determinant values when the magnitude is safe to exponentiate.
        # Otherwise show the signed log representation.
        def determinant(basis):
            if basis.det_sign == 0:
                return "0"
            if basis.log_abs_det is not None and abs(basis.log_abs_det) < 700:
                return number(basis.det_sign * math.exp(basis.log_abs_det))
            return f"{basis.det_sign:+} exp({number(basis.log_abs_det)})"
        _reload(self.basis_table, ((i, ", ".join(names[j] for j in basis.columns),
                                    determinant(basis), basis.rank, number(basis.condition),
                                    ("Feasible  |  degenerate" if basis.degenerate else status_name(basis.status)), number(basis.value))
                                   for i, basis in enumerate(result.bases, 1)))
        _reload(self.point_table, ((_vector(point.coordinates), number(point.value),
                                    "Original-space vertex" if point.extreme else "Mapped feasible point",
                                    ", ".join(map(str, point.basis_numbers))) for point in result.points))
        self._inspect_basis()

    # Reconstruct the original square submatrix and right-hand side for the selected column
    # set.
    def _inspect_basis(self, *_):
        selected = self.basis_table.selection()
        key = PROBLEMS[self.basis_problem.get()]
        result = self.study.references.get(key) if self.study else None
        if not result or not selected:
            _display(self.basis_detail, "" if not result else result.detail)
            return
        index = int(selected[0])
        basis = result.bases[index]
        model = canonical(self.study.problems[key]).model
        rows = list(result.independent_rows)
        # Select independent rows and basis columns together for the displayed B matrix.
        A = model.A[np.ix_(rows, basis.columns)]
        bound = model.b[rows]
        determinant = f"sign={basis.det_sign}, log|det B|={number(basis.log_abs_det)}"
        _display(self.basis_detail,
                 f"Basis {index+1}  |  {status_name(basis.status)}\n"
                 f"Columns {tuple(i+1 for i in basis.columns)}  |  rows {tuple(i+1 for i in rows)}\n"
                 f"B = {np.array2string(A, precision=8)}   b = {_vector(bound)}\n"
                 f"{determinant}   rank={basis.rank}   row-scaled cond={number(basis.condition)}\n"
                 f"x_B = {_vector(basis.basic)}   x_can = {_vector(basis.vector)}\n"
                 f"Original point = {_vector(basis.point)}   normalized residual = {number(basis.residual)}")

    def _penalty_run(self, key):
        model = PROBLEMS[self.exterior_problem.get()] if key == "exterior" else "modified"
        return self.study.approximations.get(model) if self.study else None

    def _show_penalty(self, key):
        caption, table, text = self.penalty_widgets[key]
        run = self._penalty_run(key)
        if not run:
            caption.set("Run the method to view the outer iterations.")
            _reload(table, ())
            _display(text, "")
            return
        caption.set(f"{status_name(run.status)}    |    {run.detail}")
        _reload(table, ((r["iteration"], number(r["coefficient"]), number(r["value"], 11),
                        number(r["weighted_term"] if key == "exterior" else r["minimum_slack"]),
                        number(max(r["inequality_violation"], r["equality_violation"])),
                        number(r["gradient_norm"]), r["inner_iterations"], status_name(r["status"]))
                       for r in stage_rows(run)))
        self._inspect_stage(key)

    # Expose the original and auxiliary objectives with feasibility and inner convergence
    # diagnostics.
    def _inspect_stage(self, key):
        _, table, text = self.penalty_widgets[key]
        selection = table.selection()
        run = self._penalty_run(key)
        if not (selection and run):
            _display(text, "")
            return
        row = stage_rows(run)[int(selection[0])]
        _display(text,
                 f"Stage {row['iteration']}   |   {status_name(row['inner_status'])}   |   start {_vector(run.initial)}\n"
                 f"x = {_vector(row['point'], 11)}\n"
                 f"Original objective = {number(row['value'], 13)}   auxiliary = {number(row['auxiliary'], 13)}\n"
                 f"Unweighted term = {number(row['term'])}   weighted term = {number(row['weighted_term'])}\n"
                 f"Inequality violation = {number(row['inequality_violation'])}   equality residual = {number(row['equality_violation'])}\n"
                 f"Min. accepted slack = {number(row['minimum_accepted_slack'])}   gap estimate = {number(row['estimated_gap'])}\n"
                 f"||grad F|| = {number(row['gradient_norm'])}   Nf = {row['function_evaluations']}   Ng = {row['gradient_evaluations']}\n"
                 f"Inner time = {number(row['elapsed_seconds'] * 1000)} ms   {row['inner_detail']}")

    # Update all views from the same study so comparisons and exports share the displayed
    # results.
    def _present(self):
        self._show_bases()
        for key in ("exterior", "barrier"):
            self._show_penalty(key)
        study = self.study
        check = study.duality if study else None
        caption = (f"Primal-dual gap {number(check.gap)}     |     "
                   f"Max complementary product {number(max(map(abs, check.row_complementarity + check.bound_complementarity)))}"
                   if check else "Solve the primal and dual to check strong duality.")
        if study and all(key in study.approximations and study.approximations[key].final for key in ("primal", "dual")):
            difference = abs(study.approximations["primal"].final.value - study.approximations["dual"].final.value)
            caption += f"     |     Exterior objective difference {number(difference)}"
        self.duality_caption.set(caption)
        self.comparison = summary(study) if study else []
        _reload(self.comparison_table, ((PROBLEM_NAMES[r["problem"]], METHOD_NAMES[r["method"]],
                                        status_name(r["status"]), number(r["objective"], 12),
                                        number(r["objective_error"]), number(max(r["inequality_violation"],
                                            r["equality_residual"]) if r["inequality_violation"] is not None else None),
                                        f'{r["candidates"]} bases' if r["method"] == "extreme" else
                                        f'{r["outer_iterations"]} outer / {r["inner_iterations"]} inner')
                                       for r in self.comparison))
        self._inspect_comparison()
        self.figures = available_figures(study) if study else {}
        options = [PLOTS[key] for key in self.figures]
        self.plot_select.configure(values=options)
        if self.plot_choice.get() not in options:
            self.plot_choice.set(options[0] if options else "")
        self._clear_plot()
        self._plot()
        self._buttons()

    def _inspect_comparison(self, *_):
        selected = self.comparison_table.selection()
        if not selected or not self.comparison:
            _display(self.comparison_detail, "")
            return
        r = self.comparison[int(selected[0])]
        detail = f"{PROBLEM_NAMES[r['problem']]} / {METHOD_NAMES[r['method']]}\n{r['detail']}\n"
        detail += f"Point = {_vector(r['point'], 12)}   objective = {number(r['objective'], 13)}\n"
        detail += (f"||x - x*|| = {number(r['solution_error'])}   inequality = {number(r['inequality_violation'])}"
                   f"   equality = {number(r['equality_residual'])}\n")
        if r["method"] == "extreme":
            ref = self.study.references[r["problem"]]
            if ref.improving_ray is not None:
                detail += f"Improving direction = {_vector(ref.improving_ray)}\n"
            if ref.multiple_optima:
                detail += "Multiple optimal solutions detected.\n"
            detail += (f"{r['nonsingular_bases']} nonsingular bases, {r['feasible_bases']} feasible bases, "
                       f"{r['vertices']} genuine vertices\n")
        else:
            detail += f"Objective evaluations {r['function_evaluations']}   gradient evaluations {r['gradient_evaluations']}\n"
        _display(self.comparison_detail, detail + f"Elapsed {number(r['elapsed_seconds'] * 1000)} ms")

    def _clear_plot(self):
        if self.canvas:
            self.canvas.figure.clear()
            self.toolbar.destroy()
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        self.drawn_plot = None
        self.plot_empty.pack(pady=25)

    # Build the selected figure only when the Plots tab is visible.
    def _plot(self, *_):
        if self.tabs.select() != str(self.pages["plots"]):
            return
        key = next((name for name, title in PLOTS.items() if title == self.plot_choice.get()), None)
        if not key or key == self.drawn_plot or key not in self.figures:
            return
        self._clear_plot()
        self.plot_empty.pack_forget()
        self.canvas = FigureCanvasTkAgg(self.figures[key](), master=self.plot_area)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_area, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()
        self.drawn_plot = key

    # Read solver parameters and optional start coordinates for the selected penalty task.
    def _settings(self, key):
        dialog = tk.Toplevel(self.window)
        dialog.title(f"{METHOD_NAMES[key]} settings")
        dialog.transient(self.window)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=15)
        body.pack(fill="both", expand=True)
        current = self.settings[key]
        variables = {}
        for i, field in enumerate(fields(current)):
            name = field.name
            ttk.Label(body, text=SETTINGS_LABELS[name]).grid(row=i, column=0, sticky="w", pady=2)
            variable = variables[name] = tk.StringVar(dialog, value=str(getattr(current, name)))
            if name == "method":
                methods = ("Newton", "BFGS", "Broyden") if key == "barrier" else ("BFGS", "Broyden")
                widget = ttk.Combobox(body, textvariable=variable, values=methods, state="readonly")
            else:
                widget = ttk.Entry(body, textvariable=variable)
            widget.grid(row=i, column=1, padx=(12, 0), sticky="ew")
        starts = {}
        targets = ("primal", "dual") if key == "exterior" else ("modified",)
        offset = len(variables)
        for i, target in enumerate(targets):
            ttk.Label(body, text=f"{PROBLEM_NAMES[target]} start").grid(row=offset+i, column=0, sticky="w")
            values = self.starts.get(target, ())
            starts[target] = tk.StringVar(dialog, value=", ".join(map(str, values)))
            ttk.Entry(body, textvariable=starts[target]).grid(row=offset+i, column=1, sticky="ew", padx=(12, 0))
        ttk.Label(body, text="Enter comma-separated coordinates. Blank selects the automatic start.",
                  style="Muted.TLabel").grid(row=offset+len(starts), column=0, columnspan=2, sticky="w", pady=(6, 0))

        def save():
            try:
                candidate = replace(current, **{name: parse(var.get(), type(getattr(current, name)),
                                                            SETTINGS_LABELS[name]) if name != "method" else var.get()
                                                for name, var in variables.items()})
                candidate.validate(key == "barrier")
                parsed = {}
                for target, var in starts.items():
                    value = var.get().strip()
                    if not value:
                        continue
                    coords = tuple(parse(part, float, f"{target} starting coordinate") for part in value.split(","))
                    # The course primal has three variables. The four original rows give the
                    # dual four coordinates.
                    expected = 4 if target == "dual" else 3
                    if len(coords) != expected:
                        raise ValueError(f"{PROBLEM_NAMES[target]} needs {expected} starting coordinates.")
                    parsed[target] = coords
            except ValueError as error:
                messagebox.showerror("Check settings", str(error), parent=dialog)
                return
            self.settings[key] = candidate
            self.starts = {**{k: v for k, v in self.starts.items() if k not in targets}, **parsed}
            self.invalidate()
            self._refresh_model()
            dialog.destroy()

        ttk.Button(body, text="Apply", style="Primary.TButton", command=save).grid(
            row=offset+len(starts)+1, column=1, sticky="e", pady=(10, 0))
        dialog.bind("<Escape>", lambda event: dialog.destroy())

    def _export(self):
        if not self.study:
            return
        directory = filedialog.askdirectory(parent=self.window, title="Choose a folder for the result bundle")
        if not directory or not self.study:
            return
        output = Path(directory) / datetime.now().strftime("lp-results-%Y%m%d-%H%M%S-%f")
        try:
            export_study(self.study, output)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not export results", str(error), parent=self.window)
            return
        self.status.set(f"Results exported to {output}")
        messagebox.showinfo("Results exported", str(output), parent=self.window)

    def _fullscreen(self, _event=None):
        self.window.attributes("-fullscreen", not self.window.attributes("-fullscreen"))

    # Cancel scheduled callbacks before destroying their window.
    def close(self):
        for task in (self.refresh_id, self.poll_id):
            if task:
                self.window.after_cancel(task)
        self.window.destroy()

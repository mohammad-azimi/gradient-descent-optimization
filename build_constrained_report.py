# Extend the English Word report with the constrained models, methods and measured results.

import argparse
import io
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Pt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from build_report import Report, math_matrix, math_run, math_subscript
from optimization.constrained.study import METHOD_NAMES, PROBLEM_NAMES


FIRST_SECTION = "13 Linear programming models"


# Reuse the existing report formatting and replace the old constrained appendix on
# regeneration.
class ExtendedReport(Report):
    def __init__(self, base):
        self.doc = Document(base)
        body = self.doc._element.body
        for line in self.doc.paragraphs:
            # Remove the previously generated appendix while preserving the original
            # sections and page settings.
            if line.text == FIRST_SECTION:
                for element in (line._p, *line._p.itersiblings()):
                    if element.tag != body.sectPr.tag:
                        body.remove(element)
                break

    def section(self, text):
        heading = self.heading(text)
        heading.paragraph_format.page_break_before = True

    # Insert editable Word math from text runs and structured equation elements.
    def formula(self, *parts):
        paragraph = self.p("")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(5)
        equation = OxmlElement("m:oMath")
        for part in parts:
            equation.append(math_run(part) if isinstance(part, str) else part)
        paragraph._p.append(equation)

    # Update the cover, running heading and abstract for the combined report.
    def update_front(self, abstract):
        title = next(paragraph for paragraph in self.doc.paragraphs if paragraph.style.name == "Title")
        title.runs[0].text = "Unconstrained and Constrained\nNumerical Optimization"
        cover_labels = {"First Order": "Gradient Methods", "Newton and": "Linear Programming",
                        "Quasi Newton Methods": "Penalty Methods"}
        for label in self.doc._element.body.xpath("./w:p//w:txbxContent//w:t"):
            if label.text in cover_labels:
                label.text = cover_labels[label.text]
        for section in self.doc.sections:
            for label in section.header._element.xpath(".//w:txbxContent//w:t"):
                if label.text == "Unconstrained Optimization Methods":
                    label.text = "Numerical Optimization Methods"

        existing = next((p for p in self.doc.paragraphs if p.text.startswith("The constrained extension")), None)
        if existing:
            existing.runs[0].text = abstract
        else:
            intro = next(p for p in self.doc.paragraphs if p.text == "1 Problem Formulation")
            intro.insert_paragraph_before(abstract)
        self.doc.core_properties.title = "Unified Framework for Unconstrained and Constrained Optimization"


# Draw the per-basis decisions for the explanation of the extreme-point algorithm.
def basis_flow():
    figure = Figure(figsize=(9, 1.65), facecolor="white")
    ax = figure.subplots()
    ax.set(xlim=(0, 9), ylim=(0, 1.65))
    ax.set_axis_off()
    ink, border = "#172738", "#c5d6e0"
    nodes = ((0.15, "Select m columns"),
             (2.35, "Check det(B),\nrank and conditioning"),
             (4.55, r"Solve $B x_B=b$" + "\n" + r"and set $x_N=0$"),
             (6.75, "Check feasibility\nand record cᵀx"))
    for i, (x, label) in enumerate(nodes):
        box = FancyBboxPatch((x, 0.84), 1.9, 0.53, boxstyle="round,pad=0.07,rounding_size=0.08",
                             facecolor="#e8f4f3" if i == 3 else "#eef4f7", edgecolor=border)
        ax.add_patch(box)
        ax.text(x + 0.95, 1.105, label, ha="center", va="center", color=ink, fontsize=11)
        if i:
            ax.annotate("", (x - 0.08, 1.105), (x - 0.24, 1.105),
                        arrowprops=dict(arrowstyle="->", color=ink, lw=1.0))
    ax.annotate("Reject a singular basis", (3.3, 0.8), (3.3, 0.32), ha="center", va="center", fontsize=9.5,
                color="#853e25", arrowprops=dict(arrowstyle="-", color="#a95942", lw=1.0))
    ax.annotate("Reject an infeasible vector", (7.7, 0.8), (7.7, 0.32), ha="center", va="center", fontsize=9.5,
                color="#853e25", arrowprops=dict(arrowstyle="-", color="#a95942", lw=1.0))
    figure.subplots_adjust(0.01, 0.02, 0.99, 0.99)
    target = io.BytesIO()
    figure.savefig(target, dpi=240)
    target.seek(0)
    return target


# Assemble the constrained sections using the saved study rather than rerunning the solvers.
def build(base, results, output, screenshot):
    stats = json.loads((results / "study.json").read_text(encoding="utf-8"))
    data = stats["summary"]
    final = {key: run["history"][-1] for key, run in stats["approximations"].items()}
    figures = results / "figures"
    report = ExtendedReport(base)
    report.update_front(
        "The constrained extension generates linear programming forms and solves the original primal and dual by "
        "basis enumeration and quadratic exterior penalty. It also solves an inequality-only variant by logarithmic "
        "barrier. The original reference objectives agree at 29 and the modified reference is 94/3.")
    report.section(FIRST_SECTION)
    report.p("The earlier sections compare unconstrained methods on the two assigned objectives. This extension reuses "
             "the numerical solver and desktop program for the three tasks in Lecture 8 [5]. Tasks 1 and 2 use the "
             "same original primal and dual. Task 3 uses the inequality-only primal.")
    report.heading("General model", 2)
    report.formula("max Z = 4x₁ + 3x₂ + 2x₃")
    for line in (
        "2x₁ + x₂ + x₃ ≤ 12", "x₁ + 2x₂ − x₃ ≤ 10", "x₁ + x₂ ≤ 8", "x₁ − x₂ + x₃ = 2",
        "x₁ ≥ 0,  x₂ ≥ 0,  x₃ ∈ ℝ",
    ):
        report.formula(line)
    report.p("We chose the coefficients to meet the required structure. The two sign restrictions model nonnegative "
             "decisions. The third decision represents a signed adjustment and can take either sign. The editor "
             "exposes the coefficients, variable signs and constraint relations.")
    report.table(("Form", "Automatic transformation", "Default dimensions"), [
        ("Symmetrical", "Split the free variable. Replace the equality by two opposite inequalities.", "5 rows, 4 variables"),
        ("Canonical", "Split the free variable. Add slack or surplus columns and retain the equality.", "4 rows, 7 variables"),
        ("Original dual", "Transpose the original matrix, exchange c and b, and determine relation and sign rules.", "3 rows, 4 variables"),
    ], [1.32, 4.12, 1.58])
    report.formula(math_subscript("A", "can"), " = ", math_matrix([[str(int(v)) for v in row] for row in [
        [2, 1, 1, -1, 1, 0, 0], [1, 2, -1, 1, 0, 1, 0], [1, 1, 0, 0, 0, 0, 1], [1, -1, 1, -1, 0, 0, 0],
    ]]), "     ", math_subscript("c", "can"), "ᵀ = (4, 3, 2, −2, 0, 0, 0)")
    report.heading("Dual of the general form", 2)
    report.formula("min W = 12y₁ + 10y₂ + 8y₃ + 2y₄")
    for line in ("2y₁ + y₂ + y₃ + y₄ ≥ 4", "y₁ + 2y₂ + y₃ − y₄ ≥ 3", "y₁ − y₂ + y₄ = 2",
                 "y₁, y₂, y₃ ≥ 0,   y₄ ∈ ℝ"):
        report.formula(line)
    report.p("For a maximization primal, a ≤ row gives a nonnegative dual variable, a ≥ row gives a nonpositive "
             "one and an equality gives a free one. A nonnegative primal variable gives a ≥ dual constraint. "
             "A nonpositive primal variable gives ≤ and a free primal variable gives an equality. "
             "The inequality and sign directions reverse for a minimization primal.")

    # Connect the derivation to the basis decisions, reconstruction and saved reference
    # results.
    report.section("14 Method of feasible extreme points")
    report.p("The canonical coefficient matrix has four independent rows and seven columns in the default primal. "
             "We enumerate all C(7, 4) = 35 four-column subsets. For dependent rows, a rank-revealing QR factorization "
             "selects independent equations. The algorithm checks consistency and tests the residual in the full model.")
    report.figure(basis_flow(), "Figure 6. Decision sequence for one candidate basis.", width=6.9)
    report.heading("Pseudocode", 2)
    for step in (
        "For each increasing m-column combination I, build B from columns I of the independent system.",
        "Check the sign and log-magnitude of det(B), then check the rank and condition of the row-scaled system.",
        "Solve B x_B = b for a nonsingular B. Insert x_B in its canonical positions and set all other entries to zero.",
        "Keep the solution if its coordinates are nonnegative within tolerance and its equality residual passes.",
        "Evaluate the original objective, record the basis and group duplicate canonical and reconstructed points.",
        "Check the compact recession slice and return the best feasible candidate with the resulting status.",
    ):
        report.p(step, style="List Number")
    report.heading("Choice of the linear system solver", 2)
    report.p("NumPy’s solve calls LAPACK GESV for a full-rank square system [7]. The LU factorization with pivoting "
             "computes one solution vector directly. Forming an inverse computes a full matrix first. Cramer’s rule "
             "repeats determinant calculations. A least-squares solve targets a residual minimizer. An iterative "
             "method would need a stopping policy and offers little gain for these small dense systems.")
    report.heading("From basic solutions to original vertices", 2)
    report.p("A split free variable may create a basic feasible point that maps inside an original edge. "
             "For example, (2, 0, 0) appears in the reconstructed primal list and lies on an edge. "
             "We require the active original normals and equality rows to span the original variable space.")
    report.table(("Model", "Bases", "Nonsingular", "Feasible bases", "Canonical points", "Original vertices"), [
        (PROBLEM_NAMES[row["problem"]], row["candidates"], row["nonsingular_bases"], row["feasible_bases"],
         row["canonical_points"], row["vertices"]) for row in data if row["method"] == "extreme"
    ], [1.50, 0.55, 1.04, 1.08, 1.28, 1.29])
    report.p("A normalized recession system checks feasibility of directions with Ad = 0 and d ≥ 0. Normalization "
             "uses the split decision variables. The slack entries then follow from the rows. A feasible witness "
             "and an improving direction certify unboundedness within tolerance. The solver reports numerical failure "
             "when the rank or residual checks prevent a conclusion.")

    # Explain the first auxiliary objective and the increasing exterior coefficient.
    report.section("15 Exterior penalty for the original primal and dual")
    report.p("Lecture 7 uses a sequence of unconstrained auxiliary problems with an increasing coefficient and "
             "a squared violation function [6]. In the calculations below, f₀ is −cᵀx for maximization and cᵀx "
             "for minimization. The inequality matrix G includes the sign bounds.")
    report.formula("g = Gx − h,     e = Ex − f,     g₊ = max(0, g)")
    report.formula("P(x) = ‖g₊‖² + ‖e‖²,     F(x; R) = f₀(x) + R P(x)")
    report.formula("∇F(x; R) = ∇f₀(x) + 2R (Gᵀg₊ + Eᵀe)")
    report.p("The squared positive part has a continuous first derivative at zero. We reuse BFGS to solve the "
             "auxiliary problems and warm-start each stage from the previous point. Backtracking imposes sufficient "
             "decrease while allowing steps smaller than the legacy Golden Section bracket.")
    report.p(f"The recorded run starts at R = 1 and multiplies R by 10. We apply Lecture 7’s R P(x) < 10⁻⁶ test "
             f"alongside an inner gradient threshold of 2 × 10⁻⁶ and residual tolerance of 10⁻⁶. "
             f"The final R is {final['primal']['coefficient']:.0e} for the primal and "
             f"{final['dual']['coefficient']:.0e} for the dual.")
    report.figure(figures / "exterior_convergence.png",
                  "Figure 7. Exterior penalty histories. The reference line for both objective traces is 29.",
                  width=6.9)
    report.p(f"The primal ends with an inequality violation of {final['primal']['inequality_violation']:.2e} "
             f"and an equality residual of {final['primal']['equality_violation']:.2e}. The value can exceed "
             "the feasible reference because the final exterior approximation has a nonzero residual.")

    # Explain the strict-feasibility requirement and the decreasing coefficient for the
    # modified primal.
    report.section("16 Interior logarithmic barrier")
    report.p("Task 3 removes the equality for the barrier calculation. The three original inequalities remain, "
             "and the two nonnegative variables contribute additional barrier terms. The unrestricted variable "
             "receives no sign bound. This treatment follows Lecture 7’s strictly feasible domain and decreasing "
             "barrier schedule [6].")
    report.formula("s = h − Gx > 0,     F(x; μ) = f₀(x) − μ ∑ ln(sᵢ)")
    report.formula("∇F = ∇f₀ + μGᵀs⁻¹,     ∇²F = μGᵀ diag(s⁻²)G")
    report.p("Phase I maximizes a shared normalized slack margin, capped at one to keep its objective bounded. "
             "The start is accepted only if every original slack is positive. Each line-search trial is capped "
             "below the first boundary and must satisfy the Armijo condition. We start at μ = 1, use a reduction "
             "factor of 0.1 and stop when mμ < 10⁻⁶ with a converged inner solve [8].")
    report.p("BFGS is the default inner solver for both penalty methods. Newton converged for the default barrier "
             "example. With the edited coefficients, the Newton variant reported an ill-conditioned matrix near "
             "the optimal face and BFGS completed the requested accuracy.")
    report.figure(figures / "barrier_convergence.png",
                  "Figure 8. Barrier coefficient, objective, minimum accepted slack and error against 94/3.",
                  width=6.55)
    report.p(f"The final minimum slack is {final['modified']['minimum_slack']:.3e}, and the final objective is "
             f"{final['modified']['value']:.11f}. Every accepted inner iterate had strictly positive slack. "
             "The estimate mμ relies on accurate inner stationarity.")

    # Compare the measured optima, objective errors and constraint residuals across the
    # three tasks.
    report.section("17 Numerical results and verification")
    report.p("The basis enumeration gives x* = (0, 5, 7) and y* = (2.5, 0, 0, −0.5). Substitution into the "
             "general models gives both objective values equal to 29. The absolute duality gap and the "
             "complementary slackness products are zero at working precision.")
    report.table(("Model and method", "Objective", "Abs. error", "Max. residual", "Status"), [
        (f"{PROBLEM_NAMES[row['problem']]} / {METHOD_NAMES[row['method']]}", f"{row['objective']:.11f}",
         f"{row['objective_error']:.3g}", f"{max(row['inequality_violation'], row['equality_residual']):.3g}",
         row["status"].capitalize())
        for row in data
    ], [2.83, 1.31, .87, 1.06, .95], font=9.2)
    report.p("Eliminating x₃ from the original primal gives x₃ = 2 − x₁ + x₂ and Z = 2x₁ + 5x₂ + 4. "
             "The inequality x₁ + x₂ ≤ 8 is redundant for this example. In the modified problem the first two "
             "inequalities imply x₁ + x₂ ≤ 22/3 and Z ≤ 24 + x₂. Equality in the bound is attainable at "
             "(0, 22/3, 14/3), where Z = 94/3.")
    report.figure(figures / "primal_geometry.png",
                  "Figure 9. Original primal after equality elimination. Dashed contours show objective levels.",
                  width=6.6)
    report.p("Independent HiGHS runs agreed with the enumerated references for the two original problems and the "
             "modified primal. The test suite also checks derivatives, floating-point rank uncertainty, multiple "
             "optima, infeasibility and unboundedness.")

    report.section("18 Experimental work and sensitivity")
    medians = {(row["problem"], row["method"]): row for row in stats.get("timing", ())}
    report.table(("Model and method", "Outer", "Inner", "Function calls", "Gradient calls", "Median ms"), [
        (f"{PROBLEM_NAMES[row['problem']]} / {METHOD_NAMES[row['method']]}",
         row["outer_iterations"] if row["outer_iterations"] is not None else "—",
         row["inner_iterations"] if row["inner_iterations"] is not None else "—",
         row["function_evaluations"] if row["function_evaluations"] is not None else "—",
         row["gradient_evaluations"] if row["gradient_evaluations"] is not None else "—",
         f"{medians[(row['problem'], row['method'])]['median_seconds'] * 1000:.2f}" if medians else "—") for row in data
    ], [2.58, .60, .58, 1.04, 1.12, .98], font=9.2)
    if medians:
        repeats = next(iter(medians.values()))["repeats"]
        report.p(f"Each median uses {repeats} additional runs. Enumeration includes the recession check. The barrier "
                 "time includes Phase I. Candidate bases, inner steps and function calls measure different operations. "
                 "The timings describe this run and depend on the machine.")
    if stats.get("sensitivity"):
        count = len(stats["sensitivity"])
        stopped = sum(row["status"] != "converged" for row in stats["sensitivity"])
        report.figure(figures / "sensitivity.png",
                      f"Figure 10. Reference errors under {count} tested schedules. The × marker identifies a "
                      "run that stayed above the requested stopping tolerance.", width=6.85)
        report.p(f"The sensitivity grid held both stopping tolerances and the 20-stage cap fixed. {stopped} of {count} "
                 "runs reached the cap. A growth factor of 2 often left the exterior residual too large. A barrier "
                 "factor of 0.5 decreased μ too slowly within this budget.")
    report.p("Increasing the exterior coefficient can make the auxiliary problem difficult to optimize. "
             "For the barrier, small slacks can magnify the Hessian entries. The application preserves failure "
             "statuses and histories for these cases. Basis enumeration grows as C(n, m), so these methods and "
             "measurements are intended for small teaching models.")

    report.section("19 Desktop workflow and reproduction")
    report.p("Open Linear programming in the existing desktop application. Enter coefficients and inspect the forms. "
             "Run all tasks to populate the results. The Candidate bases view shows the determinant, square matrix, "
             "basic solution and feasibility decision for every column combination. Editing a coefficient clears "
             "the previous results. Export results writes the current diagrams and complete machine-readable histories.")
    if screenshot.is_file():
        report.figure(screenshot,
                      "Figure 11. The comparison view after executing all three tasks on the default model.",
                      width=6.95)
    report.heading("Reproduce from Windows Command Prompt", 2)
    for command in (
        r".venv\Scripts\python.exe run_gui.py",
        r".venv\Scripts\python.exe run_constrained.py --sensitivity --timing-repeats 9",
        r".venv\Scripts\python.exe -m unittest discover -s tests -v",
    ):
        p = report.p(command)
        p.runs[0].font.name = "Courier New"
        p.runs[0].font.size = Pt(9)
    report.heading("Conclusion", 2)
    report.p("The same original model can be edited, transformed and solved by either basis enumeration or an "
             "exterior penalty sequence. The interior run uses its own inequality-only reference. Together, the "
             "results show the differences in feasibility, accuracy and numerical work on this example.")
    report.heading("Additional references", 2)
    for line in (
        "[5] Linear Programming Forms and Duality. Lecture 8, slides 2–6 and 14–16, SPbPU, 2026.",
        "[6] Constrained Minimization Methods. Lecture 7, slides 6–10 and 12–20, SPbPU, 2026.",
        "[7] NumPy Developers. numpy.linalg.solve, NumPy reference manual. "
        "https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html",
        "[8] S. Boyd and L. Vandenberghe. Convex Optimization. Cambridge University Press, 2004. "
        "Chapter 11. https://web.stanford.edu/~boyd/cvxbook/",
    ):
        report.p(line)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.doc.save(output)


# Read the report and study locations from the command line.
def main():
    parser = argparse.ArgumentParser(description="Extend the English Word report using the saved constrained run.")
    parser.add_argument("--base", type=Path, default=Path("report/Gradient_Descent_Group1_Report.docx"))
    parser.add_argument("--results", type=Path, default=Path("constrained_results"))
    parser.add_argument("--output", type=Path, default=Path("report/Gradient_Descent_Group1_Report.docx"))
    parser.add_argument("--screenshot", type=Path, default=Path("docs/linear_programming_comparison.png"))
    args = parser.parse_args()
    build(args.base, args.results, args.output, args.screenshot)


if __name__ == "__main__":
    main()

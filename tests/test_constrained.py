# Check the LP representations, basis enumeration, penalty stages and complete study
# exports.

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from optimization.constrained.extreme_points import duality_check, solve_extreme_points
from optimization.constrained.model import LinearProgram, canonical, default_problem, dual_of, symmetrical, violations
from optimization.constrained.penalty import (
    BARRIER_DEFAULT, EXTERIOR_DEFAULT, BarrierObjective, ExteriorObjective, solve_barrier, solve_exterior,
    strict_feasible_start,
)
from optimization.constrained.study import export_study, run_study, summary, verify_against_highs


def model(c, A, b, relations, signs, sense="max"):
    return LinearProgram(sense, c, np.array(A).reshape(len(b), len(c)), b, relations, signs,
                         tuple(f"x{i+1}" for i in range(len(c))))


# Estimate derivatives by centered differences independently of the analytical formulas.
def difference(function, point):
    step = 1e-5
    return np.stack([(function(point + step * axis) - function(point - step * axis)) / (2 * step)
                     for axis in np.eye(point.size)], axis=-1)


# Check equivalent substitutions, primal-dual sign rules and input validation.
class TransformationTests(unittest.TestCase):
    def test_default_forms(self):
        problem = default_problem()
        sym = symmetrical(problem)
        can = canonical(problem)
        self.assertEqual(sym.model.A.shape, (5, 4))
        self.assertEqual(sym.model.relations, ("<=",) * 5)
        assert_array_equal(sym.model.A[-1], -sym.model.A[-2])
        assert_array_equal(sym.model.b, [12, 10, 8, 2, -2])
        self.assertEqual(can.model.A.shape, (4, 7))
        self.assertEqual(can.model.relations, ("=",) * 4)
        assert_array_equal(can.model.A[:, 4:], np.eye(4)[:, :3])
        assert_array_equal(can.model.c, [4, 3, 2, -2, 0, 0, 0])
        assert_array_equal(can.reconstruct([1, 2, 1, 4, 0, 0, 0]), [1, 2, -3])

    def test_mixed_signs_mixed_relations_minimization(self):
        problem = model([1, 2, 3], [[1, -2, 0], [1, 0, -1], [1, 1, 1]], [3, -4, 1],
                        ("<=", ">=", "="), ("nonnegative", "nonpositive", "free"), "min")
        can = canonical(problem)
        sym = symmetrical(problem)
        dual = dual_of(problem)
        self.assertEqual(can.model.sense, "min")
        assert_array_equal(can.model.c, [1, -2, 3, -3, 0, 0])
        assert_array_equal(can.model.A[:, -1], [0, -1, 0])
        assert_array_equal(sym.model.A[1], [-1, 0, 1, -1])
        self.assertEqual(dual.sense, "max")
        self.assertEqual(dual.signs, ("nonpositive", "nonnegative", "free"))
        self.assertEqual(dual.relations, ("<=", ">=", "="))
        twice = dual_of(dual)
        assert_array_equal(twice.A, problem.A)
        self.assertEqual(twice.signs, problem.signs)
        self.assertEqual(twice.relations, problem.relations)

    def test_default_dual_uses_general_constraints(self):
        primal = default_problem()
        dual = dual_of(primal)
        assert_array_equal(dual.A, primal.A.T)
        assert_array_equal(dual.c, primal.b)
        assert_array_equal(dual.b, primal.c)
        self.assertEqual(dual.relations, (">=", ">=", "="))
        self.assertEqual(dual.signs, ("nonnegative", "nonnegative", "nonnegative", "free"))

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            replace(default_problem(), c=[1, 2, np.inf])
        with self.assertRaisesRegex(ValueError, "constraint"):
            replace(default_problem(), relations=("=",))
        model0 = default_problem()
        with self.assertRaises(ValueError):
            model0.c[0] = 100


# Exercise basis counts, feasibility, original vertices and exceptional LP outcomes.
class ExtremeTests(unittest.TestCase):
    # Use the hand-checkable course case to distinguish bases, unique canonical points and
    # original vertices.
    def test_all_bases_and_original_vertices(self):
        problem = default_problem()
        result = solve_extreme_points(problem)
        can = canonical(problem).model
        self.assertEqual(result.status, "optimal")
        self.assertEqual([basis.columns for basis in result.bases], list(combinations(range(7), 4)))
        self.assertEqual(result.feasible_bases, 8)
        self.assertEqual(len(result.canonical_points), 5)
        self.assertEqual(len(result.vertices), 4)
        self.assertTrue(any(basis.degenerate for basis in result.bases))
        self.assertTrue(any(basis.status == "singular" and basis.det_sign == 0 for basis in result.bases))
        self.assertTrue(any(basis.status == "negative_basic_variable" for basis in result.bases))
        for basis in result.bases:
            if basis.status == "feasible":
                assert_allclose(can.A[:, basis.columns] @ basis.basic, can.b, atol=1e-10)
                assert_allclose(can.A @ basis.vector, can.b, atol=1e-10)
                self.assertGreaterEqual(min(basis.vector), 0)
        mapped_only = [p for p in result.points if not p.extreme]
        assert_allclose([p.coordinates for p in mapped_only], [[2, 0, 0]])
        self.assertEqual(result.best_value, 29)

    def test_strong_duality_and_complementarity(self):
        primal = default_problem()
        dual = dual_of(primal)
        primary, secondary = solve_extreme_points(primal), solve_extreme_points(dual)
        self.assertEqual(secondary.best_value, 29)
        assert_allclose(secondary.best_point, [2.5, 0, 0, -0.5])
        check = duality_check(primal, primary, dual, secondary)
        self.assertEqual(check.gap, 0)
        assert_allclose(check.row_complementarity, 0)
        assert_allclose(check.bound_complementarity, 0)

    def test_negative_free_variable_and_minimization(self):
        case = model([1], [[1], [1]], [-2, -5], ("<=", ">="), ("free",), "min")
        result = solve_extreme_points(case)
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.best_point, (-5,))
        self.assertEqual(result.value, -5)
        self.assertEqual(solve_extreme_points(dual_of(case)).value, -5)

    # Distinguish a dependent equality that agrees with the model from a contradictory
    # right-hand side.
    def test_redundant_and_inconsistent_equalities(self):
        case = model([1, 2], [[1, 1], [2, 2]], [1, 2], ("=", "="), ("nonnegative",) * 2)
        result = solve_extreme_points(case)
        self.assertEqual(result.status, "optimal")
        self.assertEqual(len(result.independent_rows), 1)
        self.assertEqual(result.value, 2)
        self.assertEqual(solve_extreme_points(replace(case, b=[1, 3])).status, "infeasible")

    def test_empty_feasible_set(self):
        case = model([1], [[1]], [-1], ("<=",), ("nonnegative",))
        result = solve_extreme_points(case)
        self.assertEqual(result.status, "infeasible")
        self.assertIsNone(result.best_point)

    # Verify that a recession direction only certifies unboundedness when it improves the
    # objective.
    def test_unbounded_objective_and_unbounded_region_with_finite_optimum(self):
        case = model([1], [[1]], [2], (">=",), ("nonnegative",))
        result = solve_extreme_points(case)
        self.assertEqual(result.status, "unbounded")
        self.assertGreater(result.improving_ray[0], 0)
        self.assertIsNone(result.value)
        bounded_objective = solve_extreme_points(replace(case, sense="min"))
        self.assertEqual(bounded_objective.status, "optimal")
        self.assertEqual(bounded_objective.value, 2)
        self.assertTrue(bounded_objective.recession_rays)

    def test_recession_with_a_small_objective_coefficient(self):
        case = model([1, 1e-10], [[1, 0]], [1], ("<=",), ("nonnegative", "nonnegative"))
        self.assertEqual(solve_extreme_points(case).status, "unbounded")

    # Test both tied vertices and a zero-cost ray as evidence of multiple optima.
    def test_multiple_optima_bounded_face_and_flat_ray(self):
        case = model([1, 0], [[1, 0], [0, 1]], [1, 2], ("<=", "<="), ("nonnegative",) * 2)
        result = solve_extreme_points(case)
        self.assertEqual(result.value, 1)
        self.assertTrue(result.multiple_optima)
        case = model([1, 0], [[1, 0]], [1], ("<=",), ("nonnegative",) * 2)
        result = solve_extreme_points(case)
        self.assertEqual(result.value, 1)
        self.assertTrue(result.multiple_optima)
        self.assertTrue(result.flat_rays)

    # Expect a numerical failure status when rank depends on the selected tolerance.
    def test_numerically_ambiguous_basis_reports_uncertainty(self):
        case = model([1, 1], [[1, 1], [1, 1 + 1e-12]], [2, 2 + 1e-12], ("=", "="),
                     ("nonnegative", "nonnegative"))
        self.assertEqual(solve_extreme_points(case).status, "numerical_failure")

    def test_row_scaling_and_basis_budget(self):
        case = model([1], [[1e-80]], [2e-80], ("=",), ("nonnegative",))
        self.assertAlmostEqual(solve_extreme_points(case).value, 2)
        self.assertEqual(solve_extreme_points(default_problem(), max_bases=3).status, "basis_limit")


# Check analytical derivatives and the stopping and feasibility behavior of both outer
# methods.
class PenaltyTests(unittest.TestCase):
    def test_exterior_term_and_gradient(self):
        objective = ExteriorObjective(default_problem(), 3)
        self.assertEqual(objective.term(np.array([0, 5, 7])), 0)
        self.assertEqual(objective.term(np.array([6, 0, -4])), 0)
        self.assertEqual(objective.term(np.array([0, 0, 0])), 4)
        self.assertGreater(objective.term(np.array([-1, 0, 3])), 0)
        x = np.array([-1.0, 4.0, 9.0])
        assert_allclose(objective.gradient(x), difference(objective.value, x), rtol=2e-9, atol=2e-8)
        dx = np.array([0.1, -0.04, 0.02])
        self.assertAlmostEqual(objective.change(x, dx, objective.gradient(x)),
                               objective.value(x + dx) - objective.value(x))

    # Verify accuracy on the original primal and dual and confirm that each stage reuses the
    # previous point.
    def test_exterior_default_solves_both_models(self):
        primal = default_problem()
        for case in (primal, dual_of(primal)):
            with self.subTest(case=case.sense):
                result = solve_exterior(case)
                self.assertEqual(result.status, "converged")
                self.assertAlmostEqual(result.final.value, 29, places=5)
                self.assertLess(result.final.weighted_term, EXTERIOR_DEFAULT.outer_tolerance)
                self.assertLess(result.final.equality_violation, result.history[0].equality_violation)
                self.assertLess(max(*violations(*case.constraints(), result.final.point)),
                                EXTERIOR_DEFAULT.feasibility_tolerance)
                for previous, following in zip(result.history, result.history[1:]):
                    self.assertEqual(following.coefficient, previous.coefficient * EXTERIOR_DEFAULT.factor)
                    self.assertEqual(previous.point, following.inner.settings.initial_point)

    # Force a small inner budget and check that the outer solver reports the failure.
    def test_failed_inner_solver_does_not_converge(self):
        result = solve_exterior(default_problem(), replace(EXTERIOR_DEFAULT, max_inner=1))
        self.assertEqual(result.status, "inner_failed")
        self.assertEqual(result.final.inner.status, "max_iterations")

    def test_barrier_derivatives_and_domain(self):
        case = default_problem().without_equalities()
        objective = BarrierObjective(case, 0.8)
        x = np.array([1.0, 1.0, 0.0])
        self.assertTrue(np.all(objective.slacks(x) > 0))
        assert_allclose(objective.gradient(x), difference(objective.value, x), atol=1e-9)
        assert_allclose(objective.hessian(x), difference(objective.gradient, x), atol=1e-9)
        self.assertTrue(np.isinf(objective.term(np.zeros(3))))
        self.assertTrue(np.isinf(objective.change(x, -x, objective.gradient(x))))
        self.assertEqual(solve_barrier(case, start=(0, 0, 0)).status, "invalid_start")
        with self.assertRaisesRegex(ValueError, "inequality-only"):
            solve_barrier(default_problem())

    # Confirm a feasible Phase I start and positive slack throughout the accepted inner
    # histories.
    def test_barrier_phase_one_and_strict_accepted_points(self):
        case = default_problem().without_equalities()
        start = strict_feasible_start(case)
        G, h, _, _ = case.constraints()
        self.assertTrue(np.all(h - G @ start > 0))
        result = solve_barrier(case)
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.final.value, 94 / 3, places=6)
        self.assertLess(result.final.value, 94 / 3)
        self.assertLess(result.final.estimated_gap, BARRIER_DEFAULT.outer_tolerance)
        for stage in result.history:
            self.assertTrue(all(np.min(h - G @ row.point) > 0 for row in stage.inner.history))
        assert_allclose([stage.coefficient for stage in result.history],
                        [BARRIER_DEFAULT.factor ** k for k in range(len(result.history))])

    def test_barrier_no_interior_or_unbounded(self):
        case = model([1], [[1]], [0], ("<=",), ("nonnegative",))
        self.assertIsNone(strict_feasible_start(case))
        self.assertEqual(solve_barrier(case).status, "no_strict_start")
        unbounded = model([1], [[1]], [0], (">=",), ("nonnegative",))
        self.assertEqual(solve_barrier(unbounded).status, "unbounded")
        flat = model([0], [[1]], [0], (">=",), ("nonnegative",))
        self.assertEqual(solve_barrier(flat).status, "barrier_unbounded")


# Check that editing inputs updates the study and that saved outputs include the supporting
# evidence.
class IntegrationTests(unittest.TestCase):
    def test_changed_input_regenerates_forms_and_solution(self):
        changed = replace(default_problem(), c=[3, 2, 1], b=[14, 11, 9, 3])
        study = run_study(changed)
        assert_array_equal(study.problems["dual"].c, changed.b)
        assert_array_equal(study.problems["dual"].b, changed.c)
        self.assertTrue(all(row["match"] for row in verify_against_highs(study)))
        self.assertAlmostEqual(study.duality.gap, 0)
        self.assertTrue(study.references["modified"].multiple_optima)
        self.assertEqual(study.approximations["modified"].status, "converged")
        self.assertIsNone(next(r["solution_error"] for r in summary(study) if r["method"] == "barrier"))
        self.assertNotEqual(study.references["primal"].value, 29)
        with self.assertRaisesRegex(ValueError, "same problem"):
            run_study(default_problem(), ("barrier",), previous=study)

    def test_exports_actual_study(self):
        study = run_study(default_problem())
        self.assertEqual(len(summary(study)), 6)
        with TemporaryDirectory() as output:
            root = export_study(study, output)
            data = json.loads((root / "study.json").read_text())
            self.assertEqual(len(data["references"]["primal"]["bases"]), 35)
            self.assertEqual(data["exact_duality"]["gap"], 0)
            self.assertEqual(data["approximations"]["modified"]["status"], "converged")
            self.assertGreater(len(list(Path(output).glob("figures/*.png"))), 4)


if __name__ == "__main__":
    unittest.main()

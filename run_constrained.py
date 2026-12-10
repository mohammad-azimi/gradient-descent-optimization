# Run all constrained tasks from the command line with the course model or a supplied JSON
# model.

import argparse
import json
from pathlib import Path

from optimization.constrained.model import LinearProgram, default_problem
from optimization.constrained.study import (
    METHOD_NAMES, PROBLEM_NAMES, export_study, run_study, sensitivity, summary, timing_repeats,
    verify_against_highs,
)


# Validate the input, run the study and export the numerical evidence with optional
# sensitivity and timing runs.
def main():
    parser = argparse.ArgumentParser(description="Run the three constrained optimization demonstrations.")
    parser.add_argument("--problem", type=Path, help="Read a linear program from a JSON file.")
    parser.add_argument("--output", type=Path, default=Path("constrained_results"))
    parser.add_argument("--sensitivity", action="store_true", help="Run the coefficient sensitivity grid.")
    parser.add_argument("--timing-repeats", type=int, default=0, help="Record a median from separate repeated runs.")
    args = parser.parse_args()
    if args.timing_repeats < 0:
        parser.error("--timing-repeats must be nonnegative.")
    try:
        problem = LinearProgram(**json.loads(args.problem.read_text(encoding="utf-8"))) if args.problem else default_problem()
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    study = run_study(problem)
    # Cross-check the enumerated references with an independent LP solver before reporting
    # them.
    checks = verify_against_highs(study)
    extra = {"independent_reference": checks}
    if args.sensitivity:
        extra["sensitivity"] = sensitivity(study)
    if args.timing_repeats:
        extra["timing"] = timing_repeats(problem, args.timing_repeats)
    for row in summary(study):
        point = ", ".join(f"{value:.9g}" for value in (row["point"] or ()))
        objective = "—" if row["objective"] is None else f'{row["objective"]:.12g}'
        print(f'{PROBLEM_NAMES[row["problem"]]:16} {METHOD_NAMES[row["method"]]:16} '
              f'{row["status"]:13} obj={objective:>14}  ({point})')
    if study.duality:
        print(f"Primal-dual reference gap: {study.duality.gap:.3g}")
    print(f"Independent HiGHS checks: {sum(item['match'] for item in checks)}/{len(checks)}")
    output = export_study(study, args.output, additional=extra)
    print(f"Saved results to {output}")
    # Expose an independent-check mismatch as a nonzero process exit status for automation.
    return int(not all(item["match"] for item in checks))


if __name__ == "__main__":
    raise SystemExit(main())

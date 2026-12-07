from dataclasses import dataclass

import numpy as np


RELATIONS = ("<=", ">=", "=")
SIGNS = ("nonnegative", "nonpositive", "free")


@dataclass(frozen=True, eq=False)
class LinearProgram:
    sense: str
    c: np.ndarray
    A: np.ndarray
    b: np.ndarray
    relations: tuple
    signs: tuple
    names: tuple

    def __post_init__(self):
        c, A, b = [np.array(value, dtype=float, copy=True) for value in (self.c, self.A, self.b)]
        relations, signs, names = map(tuple, (self.relations, self.signs, self.names))
        if self.sense not in ("max", "min"):
            raise ValueError("Choose max or min.")
        if c.ndim != 1 or not c.size or b.ndim != 1 or A.shape != (b.size, c.size):
            raise ValueError("Expected c and b vectors and an A matrix of shape (len(b), len(c)).")
        if not all(np.isfinite(value).all() for value in (c, A, b)):
            raise ValueError("All coefficients must be finite.")
        if len(relations) != b.size or any(value not in RELATIONS for value in relations):
            raise ValueError("Enter one relation (<=, >= or =) for each constraint.")
        if len(signs) != c.size or any(value not in SIGNS for value in signs):
            raise ValueError("Enter one sign restriction for each variable.")
        if len(names) != c.size or len(set(names)) != c.size or any(not name for name in names):
            raise ValueError("Provide a distinct name for each variable.")
        for name, value in (("c", c), ("A", A), ("b", b)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name, value in (("relations", relations), ("signs", signs), ("names", names)):
            object.__setattr__(self, name, value)

    @property
    def objective_for_minimization(self):
        return -self.c if self.sense == "max" else self.c

    def constraints(self):
        """Return G, h, E, f with Gx <= h and Ex = f, including signed bounds."""
        equality = np.array([relation == "=" for relation in self.relations], dtype=bool)
        multipliers = np.array([-1 if relation == ">=" else 1 for relation in self.relations])
        bounds = np.array([0 if sign == "free" else (-1 if sign == "nonnegative" else 1)
                           for sign in self.signs])
        bounded = bounds != 0
        G = np.vstack(((self.A * multipliers[:, None])[~equality],
                       np.diag(bounds)[bounded]))
        h = np.r_[self.b[~equality] * multipliers[~equality], np.zeros(bounded.sum())]
        return G, h, self.A[equality], self.b[equality]

    def without_equalities(self):
        keep = np.array([relation != "=" for relation in self.relations], dtype=bool)
        return LinearProgram(self.sense, self.c, self.A[keep], self.b[keep],
                             tuple(r for r in self.relations if r != "="), self.signs, self.names)

    def format(self, objective="Z"):
        def expression(row):
            terms = []
            for value, name in zip(row, self.names):
                if value:
                    coefficient = "" if abs(value) == 1 else f"{abs(value):.8g} "
                    terms.append(("+" if value > 0 else "-", coefficient + name))
            if not terms:
                return "0"
            sign, first = terms[0]
            return ("-" if sign == "-" else "") + first + "".join(
                f" {sign} {term}" for sign, term in terms[1:]
            )

        lines = [f"{self.sense} {objective} = {expression(self.c)}"]
        lines.extend(f"  {expression(row)} {relation} {rhs:.8g}"
                     for row, relation, rhs in zip(self.A, self.relations, self.b))
        for sign, label in zip(SIGNS, (">= 0", "<= 0", "free")):
            names = ", ".join(name for name, restriction in zip(self.names, self.signs) if restriction == sign)
            if names:
                lines.append(f"  {names} {label}")
        lines.extend(["", f"A ({self.A.shape[0]} x {self.A.shape[1]}), rank {matrix_rank(self.A)}",
                      np.array2string(self.A, precision=8), f"b = {self.b}", f"c = {self.c}"])
        return "\n".join(lines)


def matrix_rank(A, rcond=1e-12):
    if not A.size:
        return 0
    scales = np.max(np.abs(A), axis=1)
    singular_values = np.linalg.svd(A / np.where(scales > 0, scales, 1)[:, None], compute_uv=False)
    return int(np.sum(singular_values > rcond * singular_values[0]))


def violations(G, h, E, f, x):
    inequality = float(np.max(G @ x - h, initial=0))
    equality = float(np.max(np.abs(E @ x - f), initial=0))
    return inequality, equality


@dataclass(frozen=True, eq=False)
class TransformedProgram:
    model: LinearProgram
    to_original: np.ndarray
    substitutions: tuple

    def reconstruct(self, variables):
        return self.to_original @ variables

    def format(self, objective="Z"):
        return self.model.format(objective) + "\n\nOriginal variables\n" + "\n".join(self.substitutions)


def _nonnegative_variables(problem, used):
    def unique(name):
        while name in used:
            name += "_"
        used.add(name)
        return name

    columns, names, substitutions = [], [], []
    for vector, name, sign in zip(np.eye(problem.c.size), problem.names, problem.signs):
        if sign == "nonnegative":
            columns.append(vector)
            names.append(name)
            substitutions.append(f"{name} = {name}")
        elif sign == "nonpositive":
            changed = unique(f"{name}-")
            columns.append(-vector)
            names.append(changed)
            substitutions.append(f"{name} = -{changed}")
        else:
            positive, negative = unique(f"{name}+"), unique(f"{name}-")
            columns.extend((vector, -vector))
            names.extend((positive, negative))
            substitutions.append(f"{name} = {positive} minus {negative}")
    return np.column_stack(columns), names, substitutions


def symmetrical(problem):
    used = set(problem.names)
    mapping, names, substitutions = _nonnegative_variables(problem, used)
    rows, rhs = [], []
    for a, bound, relation in zip(problem.A @ mapping, problem.b, problem.relations):
        if relation in ("<=", "="):
            rows.append(a)
            rhs.append(bound)
        if relation in (">=", "="):
            rows.append(-a)
            rhs.append(-bound)
    model = LinearProgram(problem.sense, problem.c @ mapping,
                          np.array(rows).reshape(len(rows), len(names)), rhs, ("<=",) * len(rows),
                          ("nonnegative",) * len(names), names)
    return TransformedProgram(model, mapping, tuple(substitutions))


def canonical(problem):
    used = set(problem.names)
    mapping, names, substitutions = _nonnegative_variables(problem, used)
    columns = []
    for index, (vector, relation) in enumerate(zip(np.eye(problem.b.size), problem.relations), 1):
        if relation == "=":
            continue
        name = f"s{index}"
        while name in used:
            name += "_"
        used.add(name)
        names.append(name)
        sign = 1 if relation == "<=" else -1
        columns.append(sign * vector)
        substitutions.append(f"{name} is the {'slack' if sign == 1 else 'surplus'} for row {index}.")
    A = problem.A @ mapping
    if columns:
        A = np.column_stack((A, *columns))
        mapping = np.pad(mapping, ((0, 0), (0, len(columns))))
    model = LinearProgram(problem.sense, problem.c @ mapping, A, problem.b, ("=",) * problem.b.size,
                          ("nonnegative",) * len(names), names)
    return TransformedProgram(model, mapping, tuple(substitutions))


def dual_of(problem):
    if problem.sense == "max":
        sense = "min"
        signs = {"<=": "nonnegative", ">=": "nonpositive", "=": "free"}
        relations = {"nonnegative": ">=", "nonpositive": "<=", "free": "="}
    else:
        sense = "max"
        signs = {"<=": "nonpositive", ">=": "nonnegative", "=": "free"}
        relations = {"nonnegative": "<=", "nonpositive": ">=", "free": "="}
    if not problem.b.size:
        raise ValueError("The studio requires at least one original constraint to construct a dual.")
    return LinearProgram(sense, problem.b, problem.A.T, problem.c,
                         tuple(relations[sign] for sign in problem.signs),
                         tuple(signs[relation] for relation in problem.relations),
                         tuple(f"y{i}" for i in range(1, problem.b.size + 1)))


def default_problem():
    return LinearProgram(
        "max", [4, 3, 2], [[2, 1, 1], [1, 2, -1], [1, 1, 0], [1, -1, 1]], [12, 10, 8, 2],
        ("<=", "<=", "<=", "="), ("nonnegative", "nonnegative", "free"), ("x1", "x2", "x3"),
    )

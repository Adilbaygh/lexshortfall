"""The exact classification behind scripts/check_minimality.py.

The script decides, for every archived certificate, whether the equations of
the alternative polyhedron restricted to its support have a unique positive
solution (an exact vertex, whose support is an IIS), a unique solution that
is not positive, many solutions or none. These tests hold that
classification to small systems whose answer is known, and to the module's
own exact solver where both apply.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from fractions import Fraction
from pathlib import Path

from lexshortfall.farkas import _solve_exact

ROOT = Path(__file__).resolve().parents[1]
MARGIN = ("margin",)


def load():
    """Import the check by path; it is a script, not a module."""
    path = ROOT / "scripts" / "check_minimality.py"
    spec = importlib.util.spec_from_file_location("check_minimality", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_minimality"] = module
    spec.loader.exec_module(module)
    return module


def column(var: int | None, a: int, margin: int) -> dict:
    out = {MARGIN: Fraction(margin)}
    if var is not None:
        out[("var", var)] = Fraction(a)
    return out


def test_an_irreducible_pair_is_a_unique_positive_solution():
    # x <= 0 and x >= 1: columns (1, -0) and (-1, 1); multipliers (1, 1)
    check = load()
    kind, solution = check.restricted(
        [column(0, 1, 0), column(0, -1, 1)], {MARGIN: Fraction(1)}
    )
    assert kind == check.UNIQUE_POSITIVE
    assert solution == [Fraction(1), Fraction(1)]


def test_a_feasible_support_has_no_solution():
    # x >= 1 alone is feasible: no multiplier cancels x
    check = load()
    kind, solution = check.restricted([column(0, -1, 1)], {MARGIN: Fraction(1)})
    assert kind == check.INCONSISTENT
    assert solution is None


def test_a_repeated_row_makes_the_solution_not_unique():
    check = load()
    kind, _ = check.restricted(
        [column(0, 1, 0), column(0, 1, 0), column(0, -1, 1)], {MARGIN: Fraction(1)}
    )
    assert kind == check.NOT_UNIQUE


def test_a_negative_unique_solution_is_not_a_vertex():
    check = load()
    kind, solution = check.restricted([column(None, 0, -1)], {MARGIN: Fraction(1)})
    assert kind == check.UNIQUE_NOT_POSITIVE
    assert solution == [Fraction(-1)]


def test_agrees_with_the_exact_solver_on_square_systems():
    check = load()
    rng = random.Random(7)
    for _ in range(20):
        n = rng.randint(2, 6)
        columns = []
        for _c in range(n):
            entries = {("var", j): Fraction(rng.randint(-5, 5), rng.randint(1, 4))
                       for j in range(n - 1)}
            entries[MARGIN] = Fraction(rng.randint(-5, 5))
            columns.append({k: v for k, v in entries.items() if v != 0})
        kind, solution = check.restricted(columns, {MARGIN: Fraction(1)})
        reference = _solve_exact(columns, {MARGIN: Fraction(1)})
        if reference is None:
            assert solution is None
        else:
            assert solution == reference
            positive = all(value > 0 for value in reference)
            assert (kind == check.UNIQUE_POSITIVE) == positive

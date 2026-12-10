"""Permanent tests for the Farkas certificates. Never deleted.

A certificate is only worth having if a wrong one is impossible, so these
tests try to break that: hand-made systems whose certificate is known,
random infeasible systems whose certificate must be minimal, random
feasible systems for which nothing may be returned, and multipliers that
are wrong in each of the ways a certificate can be wrong.
"""

from __future__ import annotations

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from lexshortfall.farkas import (
    System,
    check,
    farkas,
    indispensable,
    proved_feasible,
    system_of,
)


def make(a, b, bounds, labels=None) -> System:
    a = sparse.csr_matrix(np.atleast_2d(np.asarray(a, dtype=float)))
    b = np.asarray(b, dtype=float)
    labels = tuple(labels or [f"r{k}" for k in range(b.size)])
    return System(
        a=a,
        b=b,
        bounds=tuple(bounds),
        labels=labels,
        positions=tuple(range(b.size)),
        variable_names=tuple(f"x{j}" for j in range(a.shape[1])),
    )


def subsystem_feasible(system: System, rows, sides) -> bool:
    """Is the subsystem made of these rows and these bounds alone feasible?

    ``sides`` is a set of ``(variable, "lower" | "upper")``; every bound not
    in it is dropped, which is what "the subsystem" means for an IIS.
    """
    rows = list(rows)
    bounds = []
    for j, (low, high) in enumerate(system.bounds):
        bounds.append(
            (low if (j, "lower") in sides else None, high if (j, "upper") in sides else None)
        )
    a = system.a[rows] if rows else None
    b = system.b[rows] if rows else None
    result = linprog(
        np.zeros(system.a.shape[1]), A_ub=a, b_ub=b, bounds=bounds, method="highs"
    )
    return result.status == 0


# ---------------------------------------------------------------------------
# Known certificates
# ---------------------------------------------------------------------------


def test_two_rows_that_contradict_each_other():
    """x <= 1 and x >= 2: y = (1, 1), margin exactly one."""
    system = make([[1.0], [-1.0]], [1.0, -2.0], [(0.0, 10.0)])
    certificate = farkas(system)
    assert certificate is not None and certificate.valid
    assert certificate.exact_vertex
    assert sorted(k for k, *_ in certificate.rows) == [0, 1]
    assert certificate.bounds == ()
    assert certificate.margin == pytest.approx(1.0)


def test_a_row_against_a_bound():
    """x <= 1 as a bound and x >= 2 as a row: the bound is in the certificate."""
    system = make([[-1.0]], [-2.0], [(0.0, 1.0)])
    certificate = farkas(system)
    assert certificate is not None and certificate.exact_vertex
    assert [k for k, *_ in certificate.rows] == [0]
    assert [(j, side) for j, _, side, _ in certificate.bounds] == [(0, "upper")]


def test_a_feasible_system_gets_nothing():
    system = make([[1.0, 1.0], [-1.0, 0.0]], [2.0, 0.0], [(0.0, 5.0), (0.0, 5.0)])
    assert farkas(system) is None


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


def test_the_check_refuses_negative_multipliers():
    system = make([[1.0], [-1.0]], [1.0, -2.0], [(0.0, 10.0)])
    valid, _ = check(system, {0: 1.0, 1: -1.0})
    assert not valid


def test_the_check_refuses_a_combination_that_proves_nothing():
    system = make([[1.0], [-1.0]], [1.0, -2.0], [(0.0, 10.0)])
    valid, margin = check(system, {0: 1.0})  # x <= 1 alone is satisfiable
    assert not valid
    assert margin <= 0


def test_the_check_refuses_an_unbounded_direction():
    """A coefficient pointing at a missing bound makes the minimum -inf."""
    system = make([[1.0], [-1.0]], [1.0, -2.0], [(None, None)])
    valid, _ = check(system, {0: 1.0, 1: 1.0})  # a = 0: fine even unbounded
    assert valid
    valid, _ = check(system, {0: 2.0, 1: 1.0})  # a = 1 > 0 needs a lower bound
    assert not valid


def test_the_check_is_exact():
    """A margin of one unit in the last place is still a margin.

    1 + 2^-52 is the next float after one, so the two rows contradict each
    other by exactly 2^-52 - far below any solver tolerance, and exactly
    representable, which is the point.
    """
    eps = 2.0 ** -52
    system = make([[1.0], [-1.0]], [1.0, -(1.0 + eps)], [(0.0, 10.0)])
    valid, margin = check(system, {0: 1.0, 1: 1.0})
    assert valid
    assert margin == Fraction(eps)


# ---------------------------------------------------------------------------
# Random systems: valid, minimal, and never invented
# ---------------------------------------------------------------------------


def random_feasible(seed: int, rows: int = 6, columns: int = 4) -> System:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(rows, columns))
    point = rng.uniform(0.2, 0.8, columns)
    b = a @ point + rng.uniform(0.1, 1.0, rows)
    return make(a, b, [(0.0, 1.0)] * columns)


def made_infeasible(system: System, seed: int) -> System:
    """Add a row asking for more of c'x than the system allows."""
    rng = np.random.default_rng(seed + 1000)
    c = rng.normal(size=system.a.shape[1])
    best = linprog(-c, A_ub=system.a, b_ub=system.b, bounds=system.bounds, method="highs")
    top = -best.fun
    a = sparse.vstack([system.a, sparse.csr_matrix(-c.reshape(1, -1))])
    b = np.append(system.b, -(top + 0.5))
    return make(a.toarray(), b, system.bounds)


@pytest.mark.parametrize("seed", range(25))
def test_random_feasible_systems_get_no_certificate(seed):
    assert farkas(random_feasible(seed)) is None


@pytest.mark.parametrize("seed", range(25))
def test_random_infeasible_systems_get_a_minimal_certificate(seed):
    system = made_infeasible(random_feasible(seed), seed)
    certificate = farkas(system)
    assert certificate is not None and certificate.valid
    # the certificate is re-checked here, independently of farkas()
    valid, margin = check(system, {k: y for k, _, _, y in certificate.rows})
    assert valid and margin > 0
    # every one of these is a vertex, and minimality is claimed for it
    assert certificate.minimal
    if certificate.minimal:
        # the support is an IIS - infeasible on its own, and feasible once
        # any one of its rows or bounds is dropped. (The rest of the system
        # may hold other IISs; they are not this one.)
        rows = [k for k, *_ in certificate.rows]
        sides = {(j, side) for j, _, side, _ in certificate.bounds}
        assert not subsystem_feasible(system, rows, sides)
        for k in rows:
            assert subsystem_feasible(
                system, [r for r in rows if r != k], sides
            ), f"row {k} was redundant"
        for piece in sides:
            assert subsystem_feasible(system, rows, sides - {piece}), f"{piece} was redundant"


# ---------------------------------------------------------------------------
# On the canal
# ---------------------------------------------------------------------------


def _upperbound_tests():
    path = Path(__file__).with_name("test_upperbound.py")
    spec = importlib.util.spec_from_file_location("_ub_tests_farkas", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_on_the_canal_a_point_with_a_schedule_gets_no_certificate():
    ub = _upperbound_tests()
    assert farkas(system_of(ub.model(0.7))) is None


def test_on_the_canal_not_everybody_can_be_filled_under_restriction():
    ub = _upperbound_tests()
    certificate = farkas(system_of(ub.model(0.7), requests="all"))
    assert certificate is not None and certificate.valid
    assert any(label.startswith("request ") for _, label, _, _ in certificate.rows)


def test_on_the_canal_the_order_only_rows_are_a_subset():
    """A certificate of the order-only system is one of the full system."""
    ub = _upperbound_tests()
    programme = ub.model(0.7)
    small = system_of(programme, order_only=True, requests="all")
    full = system_of(programme, requests="all")
    certificate = farkas(small)
    assert certificate is not None
    # map each row of the small system to the identical row of the full one
    lookup = {}
    for k in range(full.b.size):
        lookup.setdefault((full.labels[k], full.positions[k]), k)
    moved = {lookup[(label, position)]: y for _, label, position, y in certificate.rows}
    valid, _ = check(full, moved)
    assert valid


def test_minimality_is_proved_without_the_exact_vertex():
    """The direct route: each one-smaller subsystem has a strictly feasible point.

    On an irreducible support - here an exact vertex's, with the vertex
    route bypassed by calling the test directly - the points are found, and
    a support with a redundant row added is rejected. The test presumes the
    support infeasible: on a support that is not an exact vertex a true
    answer would only mean that the support is feasible by itself (see the
    module docstring of lexshortfall.farkas).
    """
    from lexshortfall.farkas import _proved_minimal

    system = made_infeasible(random_feasible(3), 3)
    certificate = farkas(system)
    rows = [k for k, *_ in certificate.rows]
    sides = {(j, side) for j, _, side, _ in certificate.bounds}
    assert _proved_minimal(system, rows, sides)
    # and a support with a redundant row added is not minimal
    extra = next(k for k in range(system.b.size) if k not in rows)
    assert not _proved_minimal(system, rows + [extra], sides)


def test_excluding_a_family_removes_its_rows():
    ub = _upperbound_tests()
    programme = ub.model(0.7)
    full = system_of(programme)
    without = system_of(programme, exclude={"C8 source availability"})
    assert "C8 source availability" in full.labels
    assert "C8 source availability" not in without.labels
    assert without.b.size == full.b.size - programme.row_counts["C8 source availability"]


@pytest.mark.parametrize("seed", range(15))
def test_proved_feasible_never_lies(seed):
    """Feasible systems are usually proved so; infeasible ones never are."""
    feasible_system = random_feasible(seed)
    assert proved_feasible(feasible_system)
    assert not proved_feasible(made_infeasible(feasible_system, seed))


def test_on_the_canal_the_source_is_indispensable_to_not_all_filled():
    """Leave out C8 and every request can be met: the proof needs the source."""
    ub = _upperbound_tests()
    programme = ub.model(0.7)
    certificate = farkas(system_of(programme, requests="all"))
    essential = indispensable(programme, certificate, requests="all")
    assert "C8 source availability" in essential
    assert proved_feasible(system_of(programme))

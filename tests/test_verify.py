"""Permanent tests for the solver-independent bounds. Never deleted.

The two bounds in :mod:`lexshortfall.verify` are only worth having if they
cannot be wrong, so most of these tests try to make them wrong: random
programmes where the true level is known from the solver, multipliers that
are deliberately bad, a schedule that is off by a hair. A bound that ever
crosses the true level is a bug, however small the crossing.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from lexshortfall.leximin import RatioProgramme, max_min_level
from lexshortfall.verify import (
    first_stage,
    safe_upper_level,
    verified_first_stage,
    verified_lower_level,
)


def toy(seed: int, cap: float | None = 1.0, equality: bool = False) -> RatioProgramme:
    """A small boxed programme with affine fractions, like the canal's."""
    rng = np.random.default_rng(seed)
    n_users, n_vars, n_rows = 4, 7, 6
    a_ub = sparse.csr_matrix(rng.uniform(0.0, 1.0, (n_rows, n_vars)))
    b_ub = rng.uniform(1.0, 3.0, n_rows)
    ratio_rows = sparse.csr_matrix(rng.uniform(0.0, 0.6, (n_users, n_vars)))
    a_eq = b_eq = None
    if equality:
        a_eq = sparse.csr_matrix(rng.uniform(-1.0, 1.0, (1, n_vars)))
        b_eq = np.array([0.0])
    return RatioProgramme(
        n_vars=n_vars,
        a_ub=a_ub,
        b_ub=b_ub,
        ratio_rows=ratio_rows,
        ratio_offset=rng.uniform(0.0, 0.2, n_users),
        weights=np.ones(n_users),
        names=tuple(f"u{i}" for i in range(n_users)),
        bounds=((0.0, 2.0),) * n_vars,
        a_eq=a_eq,
        b_eq=b_eq,
        cap=cap,
    )


@pytest.mark.parametrize("seed", range(30))
def test_the_bounds_bracket_the_true_level(seed):
    ratio = toy(seed, equality=seed % 3 == 0)
    level = max_min_level(ratio)
    upper = safe_upper_level(ratio)
    lower = verified_first_stage(ratio)
    assert upper["finite"]
    assert upper["bound"] >= level
    assert upper["bound"] - level < 1.0e-7
    if lower["feasible"]:
        assert lower["level"] <= level + 1.0e-12
        assert level - lower["level"] < 1.0e-5


def test_the_cap_is_the_level_s_ceiling():
    """With fractions that could exceed one, the level stops at the cap."""
    ratio = toy(1)
    generous = RatioProgramme(
        n_vars=ratio.n_vars, a_ub=ratio.a_ub, b_ub=ratio.b_ub * 100.0,
        ratio_rows=ratio.ratio_rows * 10.0, ratio_offset=ratio.ratio_offset,
        weights=ratio.weights, names=ratio.names, bounds=ratio.bounds, cap=1.0,
    )
    upper = safe_upper_level(generous)
    assert upper["bound"] == pytest.approx(1.0, abs=1.0e-12)
    assert upper["bound"] >= 1.0


def test_bad_multipliers_make_the_bound_loose_never_wrong():
    """The bound is valid for any y >= 0, so a perturbed y must stay above."""
    from fractions import Fraction

    from lexshortfall.verify import _exact_transpose_products, _q

    ratio = toy(7)
    level = max_min_level(ratio)
    stage = first_stage(ratio)
    rng = np.random.default_rng(0)
    columns = stage.a_ub.shape[1]
    for _ in range(20):
        y = [Fraction(float(v)) for v in rng.uniform(0.0, 2.0, stage.a_ub.shape[0])]
        reduced = [Fraction(0)] * columns
        reduced[-1] = Fraction(1)
        for j, value in enumerate(_exact_transpose_products(stage.a_ub, y, columns)):
            reduced[j] -= value
        total = sum((yk * _q(bk) for yk, bk in zip(y, stage.b_ub)), Fraction(0))
        for r, (low, high) in zip(reduced, stage.bounds):
            if r:
                total += r * _q(high if r > 0 else low)
        assert float(total) >= level - 1.0e-12


def test_a_schedule_off_by_a_hair_is_refused():
    ratio = toy(3)
    stage = first_stage(ratio)
    from lexshortfall.leximin import run_linprog

    result, _, _ = run_linprog(stage.cost, stage.a_ub, stage.b_ub, stage.bounds)
    z = np.asarray(result.x[: ratio.n_vars])
    # push one variable just past its upper bound
    z = z.copy()
    z[0] = 2.0 + 1.0e-15 if z[0] > 1.0 else z[0]
    z[1] = 2.0 + 1.0e-13
    check = verified_lower_level(ratio, z)
    assert not check["feasible"]
    assert check["max_violation"] > 0.0


def test_an_exactly_feasible_schedule_is_accepted():
    ratio = toy(4)
    check = verified_lower_level(ratio, np.zeros(ratio.n_vars))
    assert check["feasible"]
    assert check["max_violation"] == 0.0
    expected = min(ratio.ratio_offset)
    assert check["level"] <= expected
    assert expected - check["level"] < 1.0e-15


# ---------------------------------------------------------------------------
# On the canal: both ends valid and tight
# ---------------------------------------------------------------------------


def _upperbound_tests():
    path = Path(__file__).with_name("test_upperbound.py")
    spec = importlib.util.spec_from_file_location("_ub_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_on_the_canal_b4_and_m0_are_bracketed_together():
    """L <= lambda(B4) <= lambda(M0) <= U, each end tight to its own optimum.

    On this test canal at 70% the two optima differ (the control law costs
    the worst-off user about a hundredth), so the test does not ask the
    bracket to close; it asks each end to be valid and to sit within 1e-6
    of the optimum it bounds. Whether the bracket closes is a finding about
    a canal, and belongs in the results, not in a test.
    """
    from lexshortfall.upperbound import order_only_programme

    ub = _upperbound_tests()
    programme = ub.model(0.7)
    lower = verified_first_stage(programme.ratio)
    upper = safe_upper_level(order_only_programme(programme))
    level = max_min_level(programme.ratio)
    loose = max_min_level(order_only_programme(programme))
    assert lower["feasible"]
    assert lower["level"] <= level <= loose <= upper["bound"]
    assert level - lower["level"] < 1.0e-6
    assert upper["bound"] - loose < 1.0e-6

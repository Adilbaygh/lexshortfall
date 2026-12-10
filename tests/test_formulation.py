"""Permanent tests for the cap of Eq. (1) and the lift that solves it. Never deleted.

What this file holds in place
-----------------------------
The fraction a user is credited with is Eq. (1), ``r_i = min{rho_i, 1}``:
water beyond a request is allowed and earns nothing. The solvers reach it
through an epigraph lift. The model the article was first submitted with
wrote the cap as a row, ``rho_i <= 1``, instead - which forbids the
over-delivery Eq. (1) only declines to reward. Two statements connect the
three, and each has tests here:

1. The lift is Eq. (1) exactly: its optimal vector of fractions is the
   lexicographic optimum of ``min{rho, cap} / w`` over the feasible set.
2. The row form is never better than Eq. (1), and it is equal exactly
   when one linear programme - :func:`cap_row_attains` - is feasible.

What a test in this file is allowed to assert
---------------------------------------------
Nothing the code under test also computes. Statement 1 is checked against
answers worked out by hand, against a closed form for the first stage,
and against a brute-force search over a grid of schedules that never
calls a solver. Statement 2 is checked against the row form solved on its
own, and the random instances are required to produce both outcomes, so
that a test that could only ever say "equal" - or only "worse" - fails
instead of passing.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
from scipy import sparse

from lexshortfall.benchmarks import haughton_filter
from lexshortfall.control import control_law
from lexshortfall.geometry import uniform_discharge
from lexshortfall.leximin import (
    LeximinError,
    RatioProgramme,
    TieBreak,
    cap_row_attains,
    epigraph,
    max_min_level,
    refine,
    solve_leximin,
    solve_utilitarian,
    with_cap_row,
)
from lexshortfall.network import corning_cascade
from lexshortfall.plant import build_plant, horizon_for, response_map
from lexshortfall.programme import assemble, movement_tie_break
from lexshortfall.scenario import Limits, one_user_per_gate

TOL = 1.0e-5


def lexicographic(a: np.ndarray, b: np.ndarray, tol: float = TOL) -> int:
    """+1 if ``a`` is lexicographically above ``b`` once both are sorted
    from the worst-off up, -1 if below, 0 if they agree to within ``tol``."""
    for x, y in zip(np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))):
        if x > y + tol:
            return 1
        if x < y - tol:
            return -1
    return 0


def programme(a_ub, b_ub, rows, offset, bounds, weights=None, names=None, cap=1.0):
    rows = np.atleast_2d(np.asarray(rows, float))
    n = rows.shape[0]
    return RatioProgramme(
        n_vars=rows.shape[1],
        a_ub=sparse.csr_matrix(np.atleast_2d(np.asarray(a_ub, float))),
        b_ub=np.asarray(b_ub, float),
        ratio_rows=sparse.csr_matrix(rows),
        ratio_offset=np.asarray(offset, float),
        weights=np.ones(n) if weights is None else np.asarray(weights, float),
        names=tuple(names or (f"u{i}" for i in range(n))),
        bounds=tuple(bounds),
        cap=cap,
    )


def uncapped(p: RatioProgramme) -> RatioProgramme:
    """The same programme with no cap at all: the fraction is rho itself."""
    return RatioProgramme(
        n_vars=p.n_vars, a_ub=p.a_ub, b_ub=p.b_ub, ratio_rows=p.ratio_rows,
        ratio_offset=p.ratio_offset, weights=p.weights, names=p.names,
        bounds=p.bounds, a_eq=p.a_eq, b_eq=p.b_eq,
    )


# ---------------------------------------------------------------------------
# Hand-worked instances
# ---------------------------------------------------------------------------


def forced_spill():
    """Serving A pushes water onto B, whether B wants it or not.

    One order, ``z`` in [0, 1]. A receives ``z``; B receives ``0.6 + 0.5 z``,
    as it would downstream of an offtake whose draw raises its head. By
    hand: Eq. (1) serves A in full at ``z = 1`` and credits B with one,
    though B receives 1.1 - the fractions are (1, 1). The row form must
    keep ``0.6 + 0.5 z <= 1``, so ``z <= 0.8`` and the best it can do is
    (0.8, 1): the row costs A a fifth of its order for no benefit to B.
    """
    return programme(
        a_ub=[[1.0]], b_ub=[1.0], rows=[[1.0], [0.5]], offset=[0.0, 0.6],
        bounds=[(0.0, 1.0)], names=("A", "B"),
    )


def test_the_lift_is_eq1_where_the_row_form_is_not():
    p = forced_spill()
    lifted = solve_leximin(p)
    assert lifted.ratios == pytest.approx([1.0, 1.0], abs=TOL)
    assert lifted.z == pytest.approx([1.0], abs=TOL)
    assert p.rho_at(lifted.z) == pytest.approx([1.0, 1.1], abs=TOL), (
        "B is credited with one while receiving more, which is Eq. (1)"
    )

    row = solve_leximin(with_cap_row(p))
    assert row.ratios == pytest.approx([0.8, 1.0], abs=TOL)
    assert lexicographic(lifted.ratios, row.ratios) == 1

    # And the one-programme test sees it, from either side.
    assert not cap_row_attains(p, lifted.ratios * p.weights)
    assert cap_row_attains(p, row.ratios * p.weights)


def test_where_nothing_is_forced_the_two_forms_agree():
    """Water-filling with room to spare, worked by hand.

    Three users, each fed by its own order ``z_i`` in [0, u_i] with
    u = (0.3, 2, 2), sharing a source of 2.5. The first can never have more
    than 0.3; the other two can be filled, with 0.2 left in the source.
    Nothing forces anybody above its request, so the row costs nothing.
    """
    p = programme(
        a_ub=[[1.0, 1.0, 1.0]], b_ub=[2.5], rows=np.eye(3), offset=np.zeros(3),
        bounds=[(0.0, 0.3), (0.0, 2.0), (0.0, 2.0)],
    )
    lifted = solve_leximin(p)
    assert lifted.ratios == pytest.approx([0.3, 1.0, 1.0], abs=TOL)
    row = solve_leximin(with_cap_row(p))
    assert lexicographic(lifted.ratios, row.ratios) == 0
    assert cap_row_attains(p, lifted.ratios * p.weights, tol=lifted.accuracy_bound)
    assert lifted.stage_saturated[0] == ("u0",)


def test_the_cap_is_on_the_unweighted_fraction():
    """A weight changes how much a user counts, not how much it asked for.

    The same three users, the middle one with weight 0.8. The first
    saturates at 0.3; the third fills at weighted level one; the middle one
    goes on to its own cap, which in weighted terms is 1 / 0.8 = 1.25 -
    above one, because the cap belongs to the unweighted fraction.
    """
    p = programme(
        a_ub=[[1.0, 1.0, 1.0]], b_ub=[2.5], rows=np.eye(3), offset=np.zeros(3),
        bounds=[(0.0, 0.3), (0.0, 2.0), (0.0, 2.0)], weights=[1.0, 0.8, 1.0],
    )
    result = solve_leximin(p)
    assert result.ratios == pytest.approx([0.3, 1.25, 1.0], abs=TOL)
    assert p.fractions_at(result.z) == pytest.approx([0.3, 1.0, 1.0], abs=TOL)
    assert result.stage_levels == pytest.approx([0.3, 1.0, 1.25], abs=TOL)


def test_over_delivery_adds_nothing_to_the_utilitarian_sum():
    """Maximising the sum of Eq. (1)'s fractions, worked by hand.

    One source of 2, two users each fed by its own order in [0, 2]. The
    sum of ``min{z_i, 1}`` is at most two and reaches it only at (1, 1):
    any water beyond a request is wasted on the sum. Uncapped, every split
    of the source would score the same, (2, 0) included.
    """
    p = programme(
        a_ub=[[1.0, 1.0]], b_ub=[2.0], rows=np.eye(2), offset=np.zeros(2),
        bounds=[(0.0, 2.0), (0.0, 2.0)],
    )
    z = solve_utilitarian(p)
    assert p.fractions_at(z) == pytest.approx([1.0, 1.0], abs=TOL)
    assert z.size == p.n_vars


def test_the_tie_break_runs_on_the_lift_and_hands_back_the_schedule():
    """Two orders feed one user; the cost picks the cheaper, the fraction holds.

    User A receives ``z_0 + z_1``, B receives ``z_2``; the source is 2. The
    lexicographic optimum is (1, 1) and says nothing about how A's water is
    split. A cost of 1 on ``z_0`` and 3 on ``z_1`` settles it at z_0 = 1.
    """
    p = programme(
        a_ub=[[1.0, 1.0, 1.0]], b_ub=[2.0], rows=[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        offset=[0.0, 0.0], bounds=[(0.0, 1.0)] * 3,
    )
    staged = solve_leximin(p)
    tie = TieBreak(
        n_extra=0, a_ub=sparse.csr_matrix((0, 3)), b_ub=np.zeros(0),
        cost=np.array([1.0, 3.0, 0.0]), bounds_extra=(),
    )
    refined = refine(p, staged, tie)
    assert refined.z.size == p.n_vars
    assert refined.z == pytest.approx([1.0, 0.0, 1.0], abs=TOL)
    assert refined.ratios == pytest.approx([1.0, 1.0], abs=TOL)
    assert refined.tie_break_cost == pytest.approx(1.0, abs=TOL)
    assert refined.accuracy_bound == pytest.approx(staged.accuracy_bound + staged.eps_sat)


# ---------------------------------------------------------------------------
# Random instances: the lift against a grid, and the row form against the lift
# ---------------------------------------------------------------------------


def head_instance(seed: int) -> RatioProgramme:
    """Two orders, three users, and a head-dependent draw.

    ``z = (z_A, z_B)`` in [0, 1.5]^2 share a source. A may draw only while
    enough passes to B (``z_A <= c + d z_B``), and B's delivery carries
    some of A's water as spill. So giving A more can force B above its
    request - the situation in which Eq. (1) and the row form part ways -
    and whether it does depends on the numbers, which is what makes these
    instances a test rather than a demonstration. C draws on both orders.
    Every third instance has unequal weights.
    """
    rng = np.random.default_rng(seed)
    g_a, g_b = rng.uniform(0.6, 1.2, 2)
    spill, offset_b = rng.uniform(0.0, 0.6), rng.uniform(0.0, 0.5)
    source = rng.uniform(0.8, 2.2)
    head_c, head_d = rng.uniform(0.0, 0.3), rng.uniform(0.5, 1.5)
    g_c = rng.uniform(0.2, 0.8, 2)
    return programme(
        a_ub=[[1.0, 1.0], [1.0, -head_d]],
        b_ub=[source, head_c],
        rows=[[g_a, 0.0], [spill, g_b], [g_c[0], g_c[1]]],
        offset=[0.0, offset_b, 0.0],
        bounds=[(0.0, 1.5), (0.0, 1.5)],
        weights=[1.0, 0.8, 1.25] if seed % 3 == 0 else None,
        names=("A", "B", "C"),
    )


SEEDS = range(30)


def grid_optimum(p: RatioProgramme, points: int = 601) -> np.ndarray:
    """The best sorted vector of Eq. (1)'s weighted fractions on a grid.

    No solver anywhere: every schedule on a square grid over the box is
    tested against the rows and scored by ``min{rho, cap} / w`` directly.
    """
    axis = np.linspace(0.0, 1.5, points)
    grid = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1)
    inside = np.all(p.a_ub @ grid <= p.b_ub[:, None] + 1e-12, axis=0)
    grid = grid[:, inside]
    rho = p.ratio_rows @ grid + p.ratio_offset[:, None]
    scored = np.sort(np.minimum(rho, p.cap) / p.weights[:, None], axis=0)
    best = np.lexsort(scored[::-1])[-1]
    return scored[:, best]


@pytest.mark.parametrize("seed", SEEDS)
def test_no_schedule_on_a_grid_beats_the_lift(seed):
    """Statement 1 against a search that never calls a solver."""
    p = head_instance(seed)
    result = solve_leximin(p)

    # What the lift returns is a schedule of the programme itself, and the
    # fractions reported for it are Eq. (1)'s at that schedule.
    assert result.z.size == p.n_vars
    assert np.all(p.a_ub @ result.z <= p.b_ub + 1e-8)
    assert result.ratios == pytest.approx(p.ratios_at(result.z))

    assert lexicographic(grid_optimum(p), result.ratios, tol=1e-6) <= 0, (
        "a schedule on the grid is lexicographically better than the lift"
    )

    # The first stage in closed form: max over z of min_i min{rho_i, cap}/w_i
    # is the lower of the uncapped max-min and the smallest cap / w_i.
    closed = min(max_min_level(uncapped(p)), float(np.min(p.cap / p.weights)))
    assert result.stage_levels[0] == pytest.approx(closed, abs=1e-7)
    assert max_min_level(p) == pytest.approx(closed, abs=1e-7)


def test_the_row_form_is_never_better_and_one_programme_says_when_it_is_equal():
    """Statement 2, on thirty instances, with both outcomes required."""
    worse = equal = 0
    for seed in SEEDS:
        p = head_instance(seed)
        lifted = solve_leximin(p)
        target = lifted.ratios * p.weights
        attains = cap_row_attains(p, target, tol=lifted.accuracy_bound)
        try:
            row = solve_leximin(with_cap_row(p)).ratios
        except LeximinError:
            # No schedule keeps every rho under the cap: the row form has
            # no answer at all, which is the far end of "worse".
            assert not attains, seed
            worse += 1
            continue
        relation = lexicographic(lifted.ratios, row)
        assert relation >= 0, f"seed {seed}: the row form beat Eq. (1)"
        assert (relation == 0) == attains, (
            f"seed {seed}: the forms {'agree' if relation == 0 else 'differ'} "
            f"but the one-programme test says {attains}"
        )
        worse += relation == 1
        equal += relation == 0
    assert worse >= 5 and equal >= 5, (
        f"{worse} worse and {equal} equal: the instances no longer exercise "
        f"both outcomes, so this test could not fail in one of its directions"
    )


# ---------------------------------------------------------------------------
# The lift itself
# ---------------------------------------------------------------------------


def test_the_lift_keeps_the_programme_rows_first_and_in_order():
    """So a dual price read off the lift still names its own row."""
    p = head_instance(4)
    lifted = epigraph(p)
    m, n, rows = p.n_vars, p.n_users, p.a_ub.shape[0]
    assert lifted.n_vars == m + n
    assert lifted.cap is None
    dense = lifted.a_ub.toarray()
    assert dense[:rows, :m] == pytest.approx(p.a_ub.toarray())
    assert not dense[:rows, m:].any()
    assert dense[rows:, :m] == pytest.approx(-p.ratio_rows.toarray())
    assert dense[rows:, m:] == pytest.approx(np.eye(n))
    assert lifted.b_ub == pytest.approx(np.concatenate([p.b_ub, p.ratio_offset]))
    assert lifted.bounds[m:] == ((None, 1.0),) * n

    result = solve_leximin(p)
    assert result.marginals.size == rows + 2 * n


def test_a_cap_must_be_a_positive_number():
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cap"):
            programme(a_ub=[[1.0]], b_ub=[1.0], rows=[[1.0]], offset=[0.0],
                      bounds=[(0.0, 1.0)], cap=bad)
    plain = programme(a_ub=[[1.0]], b_ub=[1.0], rows=[[1.0]], offset=[0.0],
                      bounds=[(0.0, 1.0)], cap=None)
    for build in (epigraph, with_cap_row):
        with pytest.raises(ValueError, match="cap"):
            build(plain)
    with pytest.raises(ValueError, match="cap"):
        cap_row_attains(plain, np.ones(1))


# ---------------------------------------------------------------------------
# On the canal
# ---------------------------------------------------------------------------

SPEC = haughton_filter(3)
BLOCKS = 6


@lru_cache(maxsize=1)
def mapping():
    plant = build_plant(corning_cascade(), SPEC)
    steps = horizon_for(BLOCKS)
    return response_map(
        plant, BLOCKS,
        law=control_law(list(plant.design_models), plant.weights, horizon=steps),
    )


@lru_cache(maxsize=8)
def canal(fraction: float, overshoot: float = 0.0):
    net = corning_cascade()
    full = [uniform_discharge(r.pool, r.pool.canal_depth_m) for r in net.reaches]
    limits = Limits(
        capacity_m3_s=tuple(full),
        nominal_m3_s=net.steady_discharges,
        level_band_m=tuple(
            (-(r.pool.canal_depth_m - r.pool.target_level_m),
             r.pool.canal_depth_m - r.pool.target_level_m)
            for r in net.reaches
        ),
        travel_rate_m3_s=tuple(0.25 * value for value in full),
        warm_up_steps=15,
    )
    scenario = one_user_per_gate(
        net, BLOCKS, limits,
        source_discharge_m3_s=fraction * net.aggregate_demand,
        lead_blocks=2, overshoot=overshoot,
    )
    return assemble(scenario, mapping())


@pytest.mark.parametrize(
    "fraction, overshoot", [(0.7, 0.0), (0.55, 0.0), (1.0, 0.5), (0.7, 0.5)]
)
def test_on_the_canal_the_criterion_decides_whether_the_row_cost_anything(
    fraction, overshoot
):
    """The same two statements on the test canal, main budget and loosened.

    With the budget at the study's own setting a user can hardly be given
    more than it ordered, and with half as much again it can; which of
    those makes the row bind is the instance's business. What is required
    is that the row form never wins and that the one programme says,
    correctly, whether it lost.
    """
    model = canal(fraction, overshoot)
    lifted = solve_leximin(model.ratio)
    attains = cap_row_attains(
        model.ratio, model.fractions_at(lifted.z), tol=lifted.accuracy_bound
    )
    try:
        row = solve_leximin(with_cap_row(model.ratio)).ratios
    except LeximinError:
        assert not attains
        return
    relation = lexicographic(lifted.ratios, row)
    assert relation >= 0
    assert (relation == 0) == attains


def test_on_the_canal_the_tie_break_keeps_every_fraction():
    """The movement tie-break on the lift holds Eq. (1)'s fractions."""
    model = canal(0.7)
    staged = solve_leximin(model.ratio)
    refined = refine(model.ratio, staged, movement_tie_break(model))
    assert refined.z.size == model.ratio.n_vars
    assert np.all(refined.ratios >= staged.ratios - staged.eps_sat - 1e-9)
    assert np.all(model.ratio.a_ub @ refined.z <= model.ratio.b_ub + 1e-7)

"""Permanent tests for the upper bound. Never deleted.

M1 is the only thing in this package that is allowed to be better than the
proposed method, and the whole point of it is the comparison, so it has to
be the *same canal*. That is what most of these tests check: not that the
free-gate programme solves, but that its plant is the plant, its filter is
the filter, and the schedule the proposed method produces is feasible
inside it. If that containment ever fails, M1 stops being a bound and
becomes a different experiment with a misleading name.

One test exists for a mistake that would not have announced itself. The
substituted programme carries the level at the *start* of each step; the
recursion naturally produces the level at the *end*. The two differ by one
step of level change - about a centimetre on this canal - so a bound
applied to the wrong one would still have looked entirely reasonable.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from lexshortfall.baselines import leximin, source_bound, upper_bound
from lexshortfall.benchmarks import haughton_filter
from lexshortfall.control import control_law
from lexshortfall.delivery import apply_filter
from lexshortfall.geometry import uniform_discharge
from lexshortfall.network import corning_cascade
from lexshortfall.plant import build_plant, horizon_for, response_map
from lexshortfall.pool import simulate_level
from lexshortfall.programme import assemble
from lexshortfall.scenario import Limits, one_user_per_gate
from lexshortfall.upperbound import (
    ORDER_ONLY_FAMILIES,
    UpperBoundError,
    free_gate_programme,
    order_only_programme,
)

SPEC = haughton_filter(3)
BLOCKS = 6
LEAD = 2
TOL = 1.0e-6


@lru_cache(maxsize=2)
def plant():
    return build_plant(corning_cascade(), SPEC)


@lru_cache(maxsize=2)
def mapping():
    steps = horizon_for(BLOCKS)
    return response_map(
        plant(),
        BLOCKS,
        law=control_law(list(plant().design_models), plant().weights, horizon=steps),
    )


def make_limits() -> Limits:
    net = corning_cascade()
    full = [
        uniform_discharge(reach.pool, reach.pool.canal_depth_m) for reach in net.reaches
    ]
    return Limits(
        capacity_m3_s=tuple(full),
        nominal_m3_s=net.steady_discharges,
        level_band_m=tuple(
            (
                -(reach.pool.canal_depth_m - reach.pool.target_level_m),
                reach.pool.canal_depth_m - reach.pool.target_level_m,
            )
            for reach in net.reaches
        ),
        travel_rate_m3_s=tuple(0.25 * value for value in full),
        warm_up_steps=15,
    )


@lru_cache(maxsize=4)
def model(fraction: float):
    net = corning_cascade()
    scenario = one_user_per_gate(
        net,
        BLOCKS,
        make_limits(),
        source_discharge_m3_s=fraction * net.aggregate_demand,
        lead_blocks=LEAD,
    )
    return assemble(scenario, mapping())


@lru_cache(maxsize=4)
def free(fraction: float):
    return free_gate_programme(model(fraction), plant())


def offtakes(programme, z: np.ndarray) -> np.ndarray:
    """What the users draw at each gate, step by step, from an order."""
    size, blocks = programme.response.size, programme.blocks
    per_gate = np.asarray(programme.spread @ z).reshape(size, blocks)
    return programme.response.delivery @ per_gate.T


def run_plant(programme, commands: np.ndarray, z: np.ndarray):
    """Drive the plant by hand: filter the commands, then run the pools.

    Deliberately written from :mod:`lexshortfall.pool` and
    :mod:`lexshortfall.delivery` rather than from the free-gate matrices, so
    that agreement between the two means something. The levels are all
    K+1 of them: the one at the start of each step and the one the run
    ends with.
    """
    net = programme.scenario.network
    steps, size = programme.steps, programme.response.size
    applied = np.column_stack(
        [apply_filter(SPEC, commands[:, index]) for index in range(size)]
    )
    drawn = offtakes(programme, z)
    levels = np.zeros((steps + 1, size))
    for reach, pool in zip(net.reaches, plant().plant_models):
        index = reach.node - 1
        children = net.children(reach.node)
        outflow = (
            np.sum([applied[:, child - 1] for child in children], axis=0)
            if children
            else np.zeros(steps)
        )
        levels[:, index] = simulate_level(
            pool, applied[:, index], outflow, drawn[:, index]
        )[: steps + 1]
    return applied, levels


def vector(programme, z: np.ndarray, commands: np.ndarray) -> np.ndarray:
    applied, levels = run_plant(programme, commands, z)
    return np.concatenate([z, commands.reshape(-1), applied.reshape(-1), levels.reshape(-1)])


def residuals(bound, x: np.ndarray):
    equality = np.abs(bound.ratio.a_eq @ x - bound.ratio.b_eq).max()
    inequality = float((bound.ratio.a_ub @ x - bound.ratio.b_ub).max())
    low = np.array([-np.inf if b[0] is None else b[0] for b in bound.ratio.bounds])
    high = np.array([np.inf if b[1] is None else b[1] for b in bound.ratio.bounds])
    return equality, inequality, float(max((low - x).max(), (x - high).max()))


# ---------------------------------------------------------------------------
# It has to be the same canal
# ---------------------------------------------------------------------------


def test_the_free_gate_plant_reproduces_the_closed_loop():
    """The two ways of writing the same plant, held against each other.

    The substituted programme folds the loop into rows; this one writes it
    as recursions. Driving the recursions with the controller's own
    commands has to give the controller's own levels, to machine
    precision. Anything looser would mean the bound is being computed on a
    slightly different canal, and a slightly different canal is enough to
    make a bound not a bound.
    """
    programme = model(0.7)
    z = leximin(programme, tie_break=False).z
    commands = programme.commands_at(z)
    _, levels = run_plant(programme, commands, z)

    # The programme's level index k is the level at the *start* of step k,
    # and it carries one sample more than the run has steps - the level the
    # run ends with - which the free-gate programme now carries as well, so
    # all K+1 are compared.
    reference = programme.levels_at(z)
    assert levels.shape == reference.shape == (programme.steps + 1, programme.response.size)
    assert np.abs(levels - reference).max() < 1.0e-12


def test_the_level_is_the_one_at_the_start_of_the_step():
    """The off-by-one that would not have announced itself.

    Reading the level at the end of the step instead of the start is a
    real difference on this canal - about a centimetre - but not a loud
    one: every number would still have looked plausible and the band would
    quietly have been applied to the wrong quantity. This measures the
    size of that difference, so the test above is known to discriminate
    between the two readings rather than passing for free.
    """
    programme = model(0.7)
    z = leximin(programme, tie_break=False).z
    net = programme.scenario.network
    applied, _ = run_plant(programme, programme.commands_at(z), z)
    drawn = offtakes(programme, z)

    shifted = np.zeros((programme.steps, programme.response.size))
    for reach, pool in zip(net.reaches, plant().plant_models):
        index = reach.node - 1
        children = net.children(reach.node)
        outflow = (
            np.sum([applied[:, child - 1] for child in children], axis=0)
            if children
            else np.zeros(programme.steps)
        )
        shifted[:, index] = simulate_level(
            pool, applied[:, index], outflow, drawn[:, index]
        )[1:]

    gap = np.abs(shifted - programme.levels_at(z)[: programme.steps]).max()
    assert gap > 1.0e-4, "the two readings of the level no longer differ"
    assert gap < 0.1, f"a step of level change of {gap} m is not a step of level change"


def test_the_proposed_schedule_is_feasible_here():
    """Containment, which is the whole reason M1 may be called a bound.

    Take the schedule the proposed method produces, plug in the
    controller's own commands as the free variable, and the result must
    satisfy every constraint of the free-gate programme. Then the
    free-gate optimum cannot be below the proposed method's, whatever the
    canal or the scarcity.
    """
    for fraction in (1.0, 0.7):
        programme, bound = model(fraction), free(fraction)
        z = leximin(programme, tie_break=False).z
        x = vector(programme, z, programme.commands_at(z))

        equality, inequality, outside = residuals(bound, x)
        assert equality < 1.0e-9, f"Q={fraction}: the plant does not hold, {equality}"
        assert inequality < TOL, f"Q={fraction}: a row is violated by {inequality}"
        assert outside < TOL, f"Q={fraction}: a bound is violated by {outside}"
        assert np.allclose(bound.ratio.ratios_at(x), programme.ratios_at(z))


def test_the_filter_is_still_there():
    """M1 removes the controller and nothing else.

    An arbitrary command schedule, filtered by the equality rows, has to
    come out the same as filtering it with the filter. The filter is not
    the study's to change, and a bound that quietly dropped it would be
    reporting on a canal that does not exist.
    """
    programme, bound = model(0.7), free(0.7)
    rng = np.random.default_rng(20260910)
    commands = rng.normal(scale=0.2, size=(programme.steps, programme.response.size))
    x = vector(programme, np.zeros(programme.ratio.n_vars), commands)

    equality = np.abs(bound.ratio.a_eq @ x - bound.ratio.b_eq).max()
    assert equality < 1.0e-9, f"the filter and the plant rows disagree by {equality}"

    applied = bound.applied_of(x)
    assert np.abs(applied[:, 0] - apply_filter(SPEC, commands[:, 0])).max() < 1.0e-12
    assert np.abs(applied - commands).max() > 1.0e-3, (
        "the filter is passing the command through unchanged, so this test "
        "would pass with no filter at all"
    )


# ---------------------------------------------------------------------------
# What it is for
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_the_upper_bound_is_above_the_proposed_method():
    """The one end-to-end solve, and the reason it is marked slow.

    Everything above checks that the free-gate programme is the same
    canal, and all of it runs in seconds. This one actually solves it -
    five thousand variables, a lexicographic stage and a saturation test
    per user - and takes minutes. It is the number the paper quotes rather
    than the check that finds a mistake, so the working run leaves it out
    and a commit that touches the solvers or the plant puts it back with
    ``-m ""``.

    Equality is a legitimate outcome and is itself worth reporting - it
    means no control layer could have done better at that scarcity - so
    the test asserts the inequality and not a strict gap.
    """
    programme = model(0.7)
    best = leximin(programme)
    bound = upper_bound(programme, plant())

    assert bound.worst >= best.worst - best.detail["accuracy_bound"]
    assert bound.code == "M1"
    # The filter has a row per step and gate, the pools one per level:
    # K+1 levels, the first fixed by the initial condition.
    size = programme.response.size
    assert bound.detail["n_equalities"] == (2 * programme.steps + 1) * size
    assert bound.z.size == programme.ratio.n_vars


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------


def test_the_decision_vector_is_laid_out_where_it_says():
    programme, bound = model(0.7), free(0.7)
    grid = programme.steps * programme.response.size
    levels = (programme.steps + 1) * programme.response.size
    assert bound.offset_command == programme.ratio.n_vars
    assert bound.offset_applied == bound.offset_command + grid
    assert bound.offset_level == bound.offset_applied + grid
    assert bound.ratio.n_vars == bound.offset_level + levels

    x = np.arange(float(bound.ratio.n_vars))
    assert bound.orders_of(x)[0] == 0.0
    assert bound.commands_of(x).shape == (programme.steps, programme.response.size)
    assert bound.levels_of(x).shape == (programme.steps + 1, programme.response.size)
    assert bound.levels_of(x)[0, 0] == float(bound.offset_level)
    assert bound.levels_of(x)[-1, -1] == float(bound.ratio.n_vars - 1)


def test_the_band_covers_the_same_levels_as_c7():
    """M1 drops the controller and nothing else, the level at the horizon included.

    The substituted programme bounds every level from the end of the
    warm-up to the horizon, the K+1-th included. The free-gate programme
    once carried only K levels and so left the last one unbounded: a
    looser set than the one the paper defines, which went unnoticed
    because the containment above holds either way. This holds the two to
    the same levels and the same band.
    """
    programme, bound = model(0.7), free(0.7)
    size, steps = programme.response.size, programme.steps
    warm = programme.scenario.limits.warm_up_steps
    band = programme.scenario.limits.level_band_m
    level_bounds = bound.ratio.bounds[bound.offset_level :]
    assert len(level_bounds) == (steps + 1) * size

    bounded = 0
    for step in range(steps + 1):
        for node in range(1, size + 1):
            low, high = level_bounds[step * size + node - 1]
            if step < warm:
                assert (low, high) == (None, None)
            else:
                assert (low, high) == tuple(band[node - 1])
                bounded += 1
    assert 2 * bounded == programme.row_counts["C7 level inside its band"]


def test_the_rows_that_mention_the_controller_are_the_only_ones_replaced():
    programme, bound = model(0.7), free(0.7)
    carried = sum(
        rows
        for name, rows in programme.row_counts.items()
        if name
        in {
            "C2 delivered flow non-negative",
            "C3 volume budget",
            "C8 source availability",
        }
    )
    # C6 runs over every step now, not from the end of the warm-up: the
    # exemption belongs to the level band and to nothing else. The storage
    # state and its reconciliation band add four rows per pool and block,
    # counting the block a run starts from.
    travel = 2 * programme.response.size * (programme.steps - 1)
    storage = 4 * programme.response.size * (programme.response.blocks + 1)
    assert bound.ratio.a_ub.shape[0] == carried + travel + storage
    # The cap is not a row to carry: it is the fraction's own definition,
    # Eq. (1), and the bound measures the same fraction with the same cap.
    assert "ratio capped at one" not in programme.row_counts
    assert bound.ratio.cap == programme.ratio.cap


def test_row_counts_that_do_not_add_up_are_refused():
    """The rows are taken by name, so the names have to account for them all."""
    from dataclasses import replace

    programme = model(0.7)
    broken = replace(programme, row_counts={"C3 volume budget": 8})
    with pytest.raises(UpperBoundError, match="row counts"):
        free_gate_programme(broken, plant())


# ---------------------------------------------------------------------------
# M0: the schedule and the water, nothing else
# ---------------------------------------------------------------------------


def _rows_of(programme, names):
    """The substituted programme's rows of the named families, in order."""
    first, pieces = 0, []
    for name, rows in programme.row_counts.items():
        if name in names and rows:
            pieces.append(programme.ratio.a_ub[first : first + rows].toarray())
        first += rows
    return np.vstack(pieces)


def test_m0_keeps_exactly_the_order_only_families():
    """Every row of M0 is a row of Z, so Z sits inside M0 by construction.

    The test checks the slicing, not the theorem: that the rows kept are
    the ones named, unchanged, and that nothing else came along.
    """
    programme = model(0.7)
    loose = order_only_programme(programme)
    expected = _rows_of(programme, set(ORDER_ONLY_FAMILIES))
    assert loose.a_ub.shape == expected.shape
    assert np.array_equal(loose.a_ub.toarray(), expected)
    assert loose.bounds == programme.ratio.bounds
    assert loose.cap == programme.ratio.cap
    assert loose.n_vars == programme.ratio.n_vars
    # and the free-gate programme carries the same rows, so M1 sits inside
    # M0 as well
    bound = free(0.7)
    carried = bound.ratio.a_ub[: expected.shape[0], : programme.ratio.n_vars]
    assert np.array_equal(carried.toarray(), expected)


def test_any_schedule_of_z_is_feasible_in_m0():
    programme = model(0.7)
    best = leximin(programme)
    loose = order_only_programme(programme)
    slack = loose.b_ub - loose.a_ub @ best.z
    assert slack.min() >= -1.0e-9


@pytest.mark.parametrize("fraction", [0.95, 0.8, 0.7])
def test_m0_is_above_the_proposed_method(fraction):
    """The cheap half of the nested chain: lambda(B4) <= lambda(M0).

    The half with M1 in the middle is the slow test above; this one runs
    in seconds because M0 has only the schedule's variables.
    """
    programme = model(fraction)
    best = leximin(programme)
    loose = source_bound(programme)
    assert loose.code == "M0"
    assert loose.worst >= best.worst - best.detail["accuracy_bound"]
    # Lexicographically, not only at the first stage - but only to the
    # accuracy the staged procedure declares for each vector: n * eps_sat
    # for M0, one tolerance more for B4 after its tie-break. Beyond the
    # first stage that is all either vector is good for, and a fixed 1e-6
    # here failed on Windows, where HiGHS returned another vertex 3.8e-6
    # away, inside both bounds.
    tolerance = best.detail["accuracy_bound"] + loose.detail["accuracy_bound"]
    a = np.sort(best.ratios)
    b = np.sort(loose.ratios)
    differ = np.flatnonzero(np.abs(a - b) > tolerance)
    if differ.size:
        assert b[differ[0]] > a[differ[0]]


def test_m0_refuses_a_programme_without_its_families():
    from dataclasses import replace

    programme = model(0.7)
    renamed = {
        ("C8 renamed" if name == "C8 source availability" else name): rows
        for name, rows in programme.row_counts.items()
    }
    with pytest.raises(UpperBoundError, match="no rows named"):
        order_only_programme(replace(programme, row_counts=renamed))

"""The source-limited ceiling of the schedule-only bound M0.

The worst-off level of M0 - the programme that keeps only the schedule and
the source (C1-C4 and C8), and so bounds every control law and every canal
from above - turns out to be a straight line in the supply level. On every
run of the study, from 95 per cent of the demand down to 30,
``(1 - lambda(M0)) / (1 - s)`` is the same number to nine digits, and that
number changes with the filter and with nothing else. This module computes
the number without the canal and without the supply level, and says how
far down the line is exact.

Why it is a line
----------------
Write the schedule as a deviation ``z`` from the nominal orders and let
``delta = 1 - s`` be the depth of the restriction. Two kinds of row are
left in M0:

* rows whose right-hand side is proportional to ``delta``: the source
  rows while the restriction is in force (the users may draw no more than
  ``N - delta N sigma(t)``, where ``sigma`` is the shape of the
  restriction and ``N`` the nominal draw), the source rows outside it
  (period means, right-hand side zero), the blocks before the
  announcement (fixed at zero) - and the deficit ``1 - rho_i``, which is
  linear in ``z`` with no constant because a user who orders nothing gets
  exactly its request;
* rows that hold at ``z = 0`` and do not scale: the order bounds C1, the
  non-negative delivery C2 and the volume budget C3.

Drop the second kind and what remains is homogeneous: every feasible
``(z, deficit)`` at depth one becomes one at depth ``delta`` when it is
multiplied by ``delta``. So the relaxed programme's worst-off deficit is
exactly ``beta * delta``, and since dropping rows can only help,

    lambda(M0)  <=  1 - beta (1 - s)        at every supply level.

The bound is attained wherever an optimal relaxed schedule also satisfies
C1-C3: those rows describe a convex set containing ``z = 0``, so the
schedule scaled down towards zero keeps satisfying them, and the
homogeneous rows scale with it. The largest such depth is one more linear
programme, and above the supply level ``1 - depth`` the line is exact.

What ``beta`` is
----------------
Every user draws through the same delivery operator ``Gamma`` and is
measured over the same window, and the users' bounds are all proportional
to their nominal draw. So the relaxed programme collapses onto the total
reduction ``w`` per block, in units of the nominal draw:

    beta = (1/T_w) min  - sum_{t in W} (Gamma w)(t)
           s.t.  (Gamma w)(t) <= -sigma(t)      while the restriction is in force
                 mean (Gamma w) <= 0            before it, and after the last block
                 w_b = 0                        before the announcement.

That is one linear programme with as many variables as there are order
blocks. The canal does not enter it, nor do the users' sizes, nor the
supply level: only the filter (through ``Gamma``), the restriction's shape,
the window and the announcement. A lower bound needs no programme at all.
When the window runs from the start of the restriction to the end of the
run, the restricted rows alone withhold ``sum sigma`` steps of nominal
draw and the rows after the last block cannot give any back, so

    beta  >=  sum_t sigma(t) / T_w         the water balance.

The difference between the two is what the filter and the block grid cost
on top of the water itself.

When it applies
---------------
The argument needs the scenario to be built the way the study builds it,
and :func:`source_ceiling` checks each condition rather than assuming it:
one window shared by every user, a request equal to the nominal draw over
that window, no conveyance losses between the source and the outlets, one
announcement block, one outlet headroom and one overshoot for everybody,
and the cap of Eq. (1) at or above one. A scenario that breaks any of them
is refused, because the line would then be a coincidence of the numbers
rather than a consequence of the rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from lexshortfall.leximin import LeximinError, run_linprog
from lexshortfall.programme import source_rows
from lexshortfall.scenario import Scenario

__all__ = [
    "CeilingError",
    "SourceCeiling",
    "restriction_share",
    "source_ceiling",
]

#: Any supply strictly between nothing and the nominal draw gives the same
#: restriction shape; one half keeps every number exact in binary.
SHAPE_SUPPLY = 0.5

#: How much the depth programme may exceed the computed slope. ``beta`` is
#: a solver's optimum, so asking for it exactly could make the scaled
#: schedule infeasible by a rounding error and report no depth at all.
SLOPE_SLACK_REL = 1.0e-9

#: Relative tolerance for the conditions that are equalities on paper.
EXACT_REL = 1.0e-12


class CeilingError(ValueError):
    """The scenario lies outside the conditions the ceiling is proved under."""


@dataclass(frozen=True)
class SourceCeiling:
    """``lambda(M0) <= 1 - beta (1 - s)``, with equality for ``s >= 1 - depth``.

    ``reduction`` is an optimal total reduction per block at depth one, in
    units of the nominal draw. ``water_balance`` is the closed-form lower
    bound on ``beta``, or ``None`` when the window does not run from the
    start of the restriction to the end of the run.
    """

    beta: float
    depth: float
    water_balance: float | None
    reduction: tuple[float, ...]
    window_steps: int
    restricted_steps: float
    method: str
    depth_method: str

    def level(self, supply: float) -> float:
        """The line at a supply level, as a fraction of the nominal draw."""
        return 1.0 - self.beta * (1.0 - float(supply))

    @property
    def exact_from(self) -> float:
        """The lowest supply level at which the line is M0's level."""
        return 1.0 - self.depth

    def holds(self, supply: float, slack: float = 1.0e-9) -> bool:
        """Whether the line is exact at this supply level."""
        return float(supply) >= self.exact_from - slack


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= EXACT_REL * max(1.0, abs(a), abs(b))


def _conditions(scenario: Scenario) -> tuple[tuple[int, int], int, float, float | None]:
    """Check what the proof needs; return the window, announcement, overshoot, headroom."""
    users = scenario.users
    if scenario.excluded:
        raise CeilingError(
            "some users are left out of the objective; the weighted average the "
            "proof takes over all users no longer bounds the worst-off one"
        )
    windows = {tuple(user.window) for user in users}
    if len(windows) != 1:
        raise CeilingError(f"the users are measured over different windows: {sorted(windows)}")
    window = windows.pop()
    if not 0 <= window[0] <= window[1] < scenario.horizon:
        raise CeilingError(f"the window {window} is not inside the run of {scenario.horizon} steps")
    for user in users:
        if user.nominal_m3_s <= 0.0:
            raise CeilingError(f"{user.name}: a user with no nominal draw has no share to scale")
        if not _close(user.nominal_volume_m3(scenario.dt_s), user.demand_m3):
            raise CeilingError(
                f"{user.name}: the request is not the nominal draw over the window, so "
                f"ordering nothing does not give a fraction of one and the deficit has "
                f"a constant term"
            )
    if scenario.loss_factor is not None and any(f != 1.0 for f in scenario.loss_factor):
        raise CeilingError(
            "the canal loses water between the source and the outlets, so the source "
            "rows outside the restriction do not vanish at the nominal schedule"
        )
    if scenario.ratio_cap < 1.0:
        raise CeilingError(f"a cap of {scenario.ratio_cap} on Eq. (1) is below one")
    announced = {user.announced_block for user in users}
    if len(announced) != 1:
        raise CeilingError(f"the users are told at different blocks: {sorted(announced)}")
    overshoot = {user.overshoot for user in users}
    if len(overshoot) != 1:
        raise CeilingError(f"the users have different volume allowances: {sorted(overshoot)}")
    ratios = [
        None if user.max_order_m3_s is None else user.max_order_m3_s / user.nominal_m3_s
        for user in users
    ]
    if any(value is None for value in ratios):
        if any(value is not None for value in ratios):
            raise CeilingError("some users have an outlet headroom and some do not")
        kappa = None
    else:
        kappa = ratios[0]
        if not all(_close(value, kappa) for value in ratios):
            raise CeilingError(f"the users have different outlet headrooms: {sorted(set(ratios))}")
        if kappa < 1.0:
            raise CeilingError(f"an outlet headroom of {kappa} forbids the nominal order itself")
    window_steps = window[1] - window[0] + 1
    allowance = (1.0 + next(iter(overshoot))) * window_steps - scenario.blocks * scenario.steps_per_block
    if allowance < 0.0:
        raise CeilingError("the volume budget forbids the nominal orders themselves")
    return window, announced.pop(), next(iter(overshoot)), kappa


def restriction_share(scenario: Scenario) -> np.ndarray:
    """``sigma(t)``: how much of the cut is in force at each step, from 0 to 1.

    Read off the scenario's own source profile rather than rewritten here,
    so that the shape the ceiling uses is the shape the programme uses.
    """
    nominal = scenario.nominal_draw_m3_s
    shaped = replace(scenario, source_discharge_m3_s=SHAPE_SUPPLY * nominal)
    profile = np.asarray(shaped.source_profile(), dtype=float)
    return (nominal - profile) / ((1.0 - SHAPE_SUPPLY) * nominal)


def reduction_profile(
    scenario: Scenario, gamma: np.ndarray, ceiling: SourceCeiling
) -> np.ndarray:
    """The slope programme's solution written out step by step, at depth one.

    Three columns, one row per plant step, each a reduction below the
    nominal draw in units of the depth times the nominal draw - so all
    three are positive where water is withheld:

    0. ``sigma(t)``, the share of the cut in force;
    1. ``-w``, the optimal total reduction of :func:`source_ceiling`, held
       over its block and zero after the last block;
    2. ``-(Gamma w)(t)``, that reduction as the filter delivers it.

    Inside the restriction column 2 covers column 0 at every step, and its
    mean over the window is ``beta``. The programme may have more than one
    optimal ``w``; this is the one the solver returned, so the columns are a
    witness to the slope, not the only schedule that attains it.
    """
    gamma = np.asarray(gamma, dtype=float)
    steps, blocks = gamma.shape
    w = np.asarray(ceiling.reduction, dtype=float)
    if w.shape != (blocks,) or steps != scenario.horizon:
        raise CeilingError(
            f"the ceiling has {w.size} blocks and the operator is {steps} x {blocks}; "
            f"the scenario has {scenario.blocks} blocks over {scenario.horizon} steps"
        )
    per_block = scenario.steps_per_block
    held = np.zeros(steps)
    held[: blocks * per_block] = -np.repeat(w, per_block)
    # Adding zero turns the -0.0 of an untouched block into 0.0, so that the
    # written table does not print a sign that means nothing.
    return np.column_stack([restriction_share(scenario), held, -(gamma @ w)]) + 0.0


def _solved(answer, what: str):
    """The solver's result and the algorithm that gave it, or why there is none."""
    result, used, kind = answer
    if kind is not None or not result.success:
        raise LeximinError(
            f"source ceiling, {what}: {used} returned status {result.status} "
            f"({result.message})"
        )
    return result, used


def source_ceiling(scenario: Scenario, gamma: np.ndarray) -> SourceCeiling:
    """The slope ``beta``, the exact range and the water balance of M0's line."""
    gamma = np.asarray(gamma, dtype=float)
    window, announced, overshoot, kappa = _conditions(scenario)
    steps, blocks = gamma.shape
    if blocks != scenario.blocks or steps != scenario.horizon:
        raise CeilingError(
            f"the delivery operator is {steps} x {blocks}, the scenario "
            f"{scenario.horizon} x {scenario.blocks}"
        )
    nominal = scenario.nominal_draw_m3_s
    shaped = replace(scenario, source_discharge_m3_s=SHAPE_SUPPLY * nominal)
    rows, values = source_rows(shaped, gamma)

    # Every user's columns of every source row must be the same rows: that
    # is "one delivery operator and no losses", checked on the rows the
    # programme itself uses rather than on the arguments that built them.
    n_users = len(scenario.users)
    own = rows[:, :blocks]
    for index in range(1, n_users):
        if not np.array_equal(rows[:, index * blocks : (index + 1) * blocks], own):
            raise CeilingError(
                f"{scenario.users[index].name} draws on the source differently from "
                f"{scenario.users[0].name}; the programme does not collapse onto the "
                f"total reduction"
            )
    rhs = values / ((1.0 - SHAPE_SUPPLY) * nominal)
    share = restriction_share(scenario)

    first, last = window
    window_steps = last - first + 1
    cost = -gamma[first : last + 1].sum(axis=0) / window_steps
    fixed = [(0.0, 0.0) if block < announced else (None, None) for block in range(blocks)]
    slope, slope_method = _solved(run_linprog(cost, own, rhs, fixed), what="slope")
    beta = float(slope.fun)

    # The depth: the largest delta at which some optimal relaxed schedule,
    # scaled to delta, still satisfies C1-C3. In y = delta * w it is linear.
    a_rows, b_rows = [], []
    a_rows.append(np.hstack([own, -rhs.reshape(-1, 1)]))            # source rows
    b_rows.append(np.zeros(own.shape[0]))
    bound = beta + SLOPE_SLACK_REL * max(1.0, abs(beta))
    a_rows.append(np.hstack([cost, [-bound]]).reshape(1, -1))      # optimal deficit
    b_rows.append(np.zeros(1))
    a_rows.append(np.hstack([-gamma, np.zeros((steps, 1))]))        # C2
    b_rows.append(np.ones(steps))
    per_block = float(scenario.steps_per_block)
    a_rows.append(np.hstack([np.full(blocks, per_block), [0.0]]).reshape(1, -1))  # C3
    b_rows.append(np.array([(1.0 + overshoot) * window_steps - blocks * per_block]))
    ceiling = None if kappa is None else kappa - 1.0
    box = [
        (0.0, 0.0) if block < announced else (-1.0, ceiling) for block in range(blocks)
    ] + [(0.0, 1.0)]
    goal = np.zeros(blocks + 1)
    goal[-1] = -1.0
    deep, depth_method = _solved(
        run_linprog(goal, np.vstack(a_rows), np.concatenate(b_rows), box), what="depth"
    )
    depth = float(deep.x[-1])

    water = None
    covers = first == scenario.source_nominal_until and last == steps - 1
    if covers:
        water = float(share[first:].sum()) / window_steps
    return SourceCeiling(
        beta=beta,
        depth=depth,
        water_balance=water,
        reduction=tuple(float(value) for value in slope.x),
        window_steps=window_steps,
        restricted_steps=float(share.sum()),
        method=slope_method,
        depth_method=depth_method,
    )

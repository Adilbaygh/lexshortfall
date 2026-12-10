"""M1: the same canal with the controller taken out, as a bound.

Every other alternative in :mod:`lexshortfall.baselines` competes. This one
does not. It answers a different question, and the paper has to be able to
answer it before it claims anything: *how much of what the users do not
get is the fairness criterion's fault, and how much is the canal's?*

M1 removes the one thing this study is not allowed to touch - the
controller - and lets an optimiser choose the gate commands directly,
under the same physical limits as everybody else. Whatever it reaches is
what the canal could deliver if the control layer were perfect. If the
proposed method is already close to it, there is nothing left to win by
redesigning the controller, and the paper can say so with a number. If it
is far from it, the paper has to say that too.

What is removed, and what is emphatically not
---------------------------------------------
Removed: the structured LQ feedback law and its observer. The gate
command becomes a free variable at every step.

Kept, unchanged: the pool models, the transport delays, the conveyance
and travel limits, the level band, the source restriction, the volume
budget, the deadline windows - and **the low-pass filter**. The filter is
not part of the controller; it sits between the controller and the plant
and in front of every planned offtake, and this study never touches it.
Keeping it is also what makes the bound a bound: a schedule the proposed
method can produce is feasible here with the controller's own commands
plugged in as the free variable, so this feasible set contains that one,
and its optimum cannot be worse.
``test_the_proposed_schedule_is_feasible_here`` checks that containment
on the real canal rather than leaving it as an argument.

How it is written down
----------------------
The closed loop was substituted away in :mod:`lexshortfall.programme`,
because there the levels and commands were affine in the order and could
be folded into the rows. Here they cannot: the command is free, so the
plant has to appear as itself. It does, as two recursions written as
equality constraints, both sparse:

* the filter, as its own difference equation, turning the commanded flow
  into the applied one - seven coefficients a row, not a full triangular
  matrix;
* the pool, as the third-order difference equation of the source, in the
  applied flows and the levels.

The decision vector is ``[z, u, a, y]``: the orders, the commanded gate
flows, the applied gate flows, and the levels. A run of K steps has K
commands and K applied flows per gate but K+1 levels per pool - the one at
the start of each step and the one the run ends with - exactly as the
substituted programme has, and the level band is imposed on all of them
after the warm-up, the last included. Everything is a deviation from the
published steady state, as everywhere else in this package, so the run
starts from rest and stays there when nothing is ordered.

Why the conveyance and travel limits act on the commanded flow
--------------------------------------------------------------
Because that is where they act in the programme this is a bound for. The
comparison is only worth making if the two feasible sets differ in one
thing, and the one thing here is the controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from lexshortfall.config import CONVEYANCE_EFFICIENCY
from lexshortfall.leximin import RatioProgramme
from lexshortfall.plant import CanalPlant
from lexshortfall.programme import Programme

__all__ = [
    "UpperBoundError",
    "FreeGatePlant",
    "free_gate_programme",
    "ORDER_ONLY_FAMILIES",
    "order_only_programme",
]

#: The rows of the substituted programme that mention the schedule and the
#: flow it delivers, and nothing else: no gate, no level, no storage, no
#: controller. C1 and C4 are bounds on the schedule and travel with
#: ``RatioProgramme.bounds``; the three below are rows. This is the family
#: the paper calls O, and it is the whole of M0.
ORDER_ONLY_FAMILIES = (
    "C2 delivered flow non-negative",
    "C3 volume budget",
    "C8 source availability",
)


class UpperBoundError(ValueError):
    """Raised when the free-gate programme cannot be built."""


@dataclass(frozen=True)
class FreeGatePlant:
    """The free-gate programme, and where each quantity sits inside it.

    ``ratio`` is the programme itself, ready for the lexicographic
    procedure. The rest is bookkeeping: the decision vector is one long
    array and these are the offsets that turn a solution back into
    schedules, commands and levels.
    """

    ratio: RatioProgramme
    steps: int
    size: int
    blocks: int
    n_users: int
    offset_command: int
    offset_applied: int
    offset_level: int

    @property
    def n_orders(self) -> int:
        return self.n_users * self.blocks

    def orders_of(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float)[: self.n_orders]

    def _grid(self, x: np.ndarray, offset: int, samples: int) -> np.ndarray:
        block = np.asarray(x, dtype=float)[offset : offset + samples * self.size]
        return block.reshape(samples, self.size)

    def commands_of(self, x: np.ndarray) -> np.ndarray:
        return self._grid(x, self.offset_command, self.steps)

    def applied_of(self, x: np.ndarray) -> np.ndarray:
        return self._grid(x, self.offset_applied, self.steps)

    def levels_of(self, x: np.ndarray) -> np.ndarray:
        """K+1 levels per pool: at the start of each step, then at the end."""
        return self._grid(x, self.offset_level, self.steps + 1)


def _index(offset: int, step: int, node: int, size: int) -> int:
    """Column of a per-step, per-reach quantity, step-major as elsewhere."""
    return offset + step * size + (node - 1)


def _filter_rows(
    spec, steps: int, size: int, offset_command: int, offset_applied: int, columns: int
):
    """The filter's own difference equation, one row per reach and step.

    ``den[0] a[k] + sum_{j>0} den[j] a[k-j] = sum_i num[i] u[k-i]``, with
    everything before the start at zero because the filter is started from
    rest - the same state the closed-loop simulation starts it in.
    """
    numerator, denominator = spec.coefficients()
    numerator = np.asarray(numerator, dtype=float).ravel()
    denominator = np.asarray(denominator, dtype=float).ravel()
    if denominator[0] == 0.0:
        raise UpperBoundError("the filter's leading denominator coefficient is zero")

    rows, cols, values = [], [], []
    row = 0
    for step in range(steps):
        for node in range(1, size + 1):
            for lag, coefficient in enumerate(denominator):
                if step - lag < 0 or coefficient == 0.0:
                    continue
                rows.append(row)
                cols.append(_index(offset_applied, step - lag, node, size))
                values.append(float(coefficient))
            for lag, coefficient in enumerate(numerator):
                if step - lag < 0 or coefficient == 0.0:
                    continue
                rows.append(row)
                cols.append(_index(offset_command, step - lag, node, size))
                values.append(-float(coefficient))
            row += 1
    return sparse.csr_matrix(
        (values, (rows, cols)), shape=(steps * size, columns)
    ), np.zeros(steps * size)


def _pool_rows(
    programme: Programme,
    plant: CanalPlant,
    offtake_rows: sparse.csr_matrix,
    offset_applied: int,
    offset_level: int,
    columns: int,
):
    """The pool recursion of the source, as equality constraints.

    For the third-order model, collecting the homogeneous part,

        Y[k+1] = (1 + a1 + a2) Y[k] - (2 a1 + a2) Y[k-1] + a1 Y[k-2]
                 + b1 A[k-tau] - b2 A[k-tau-1] + b3 A[k-tau-2]
                 - c1 W[k] + c2 W[k-1] - c3 W[k-2],

    where ``A`` is the applied inflow of that reach and ``W`` is
    everything leaving at its downstream end: the applied inflows of its
    children plus the offtake the users at its gate draw.

    Which level is which
    --------------------
    ``Y[k]`` is the level at the **start** of step ``k``, because that is
    the one the substituted programme carries and bounds. Getting this
    wrong is not a small error and it is not a loud one: the two readings
    differ by a single step of level change, about a centimetre here, so
    the bound would quietly be applied to the wrong quantity and every
    number would still look plausible.
    ``test_the_free_gate_plant_reproduces_the_closed_loop`` pins the two
    together on the real canal.

    So the first row of each reach is not a recursion at all but the
    initial condition, and the recursion fills in the rest, up to and
    including ``Y[K]``, the level the run ends with: K steps give K+1
    levels, and the substituted programme bounds the last one too. The
    recursion used to stop at ``Y[K-1]``, which left the level at the
    horizon out of this programme and its band with it - a looser set than
    the one the paper defines, so still a bound, but not the bound it
    names. The level before the run is held at that same initial value,
    exactly as the simulation holds it, and where such a term appears it
    moves to the right-hand side as the constant it is.

    The offtake is affine in the order, so those coefficients land in the
    order columns; that is the only place the two halves of the decision
    vector meet.
    """
    network = programme.scenario.network
    steps, size = programme.steps, programme.response.size
    indptr = offtake_rows.indptr
    indices = offtake_rows.indices
    data = offtake_rows.data
    # The baseline level array carries one sample more than the run has
    # steps - the level the run starts from, and one after each step - so
    # it is reshaped against that length and not against ``steps``.
    initial = np.asarray(programme.response.baseline_levels, dtype=float).reshape(
        programme.response.level_steps, size
    )[0]

    rows, cols, values = [], [], []
    constants = np.zeros((steps + 1) * size)
    row = 0

    for reach, model in zip(network.reaches, plant.plant_models):
        node = reach.node
        children = network.children(node)
        start = float(initial[node - 1])

        def add(step: int, offset: int, target: int, coefficient: float) -> None:
            if step < 0 or coefficient == 0.0:
                return
            rows.append(row)
            cols.append(_index(offset, step, target, size))
            values.append(float(coefficient))

        def add_level(step: int, coefficient: float) -> None:
            """A level term, or the constant it becomes before the start."""
            if coefficient == 0.0:
                return
            if step < 0:
                constants[row] += coefficient * start
                return
            rows.append(row)
            cols.append(_index(offset_level, step, node, size))
            values.append(float(coefficient))

        # The initial condition, as its own row.
        add_level(0, 1.0)
        constants[row] -= start
        row += 1

        for step in range(steps):
            add_level(step + 1, 1.0)
            drawn: list[tuple[int, float]] = []

            if model.order == 1:
                b1 = model.b[0]
                c1 = model.c[0]
                add_level(step, -1.0)
                add(step - model.tau - model.tau_bar, offset_applied, node, -b1)
                drawn.append((step - model.tau_bar, c1))
            else:
                b1, b2, b3 = model.b
                c1, c2, c3 = model.c
                a1, a2 = model.alpha
                add_level(step, -(1.0 + a1 + a2))
                add_level(step - 1, 2.0 * a1 + a2)
                add_level(step - 2, -a1)
                add(step - model.tau, offset_applied, node, -b1)
                add(step - model.tau - 1, offset_applied, node, b2)
                add(step - model.tau - 2, offset_applied, node, -b3)
                drawn.extend([(step, c1), (step - 1, -c2), (step - 2, c3)])

            # Everything leaving at the downstream end, with its sign: the
            # children's applied inflows, and the offtake, which is affine
            # in the order and so lands in the order columns.
            for when, coefficient in drawn:
                if when < 0 or coefficient == 0.0:
                    continue
                for child in children:
                    add(when, offset_applied, child, coefficient)
                source = when * size + node - 1
                for entry in range(indptr[source], indptr[source + 1]):
                    rows.append(row)
                    cols.append(int(indices[entry]))
                    values.append(coefficient * float(data[entry]))
            row += 1

    matrix = sparse.coo_matrix(
        (values, (rows, cols)), shape=(row, columns)
    ).tocsr()
    matrix.sum_duplicates()
    return matrix, -constants[:row]


def _offtake_rows(programme: Programme) -> sparse.csr_matrix:
    """Offtake drawn at each reach and step, as a function of the order.

    The delivery operator already carries the zero-order hold and the
    filter, so this is only a matter of sending each user's blocks to the
    gate it draws from and stacking the reaches step by step.
    """
    steps, size = programme.steps, programme.response.size
    blocks = programme.blocks
    gamma = np.asarray(programme.response.delivery, dtype=float)

    rows, cols, values = [], [], []
    for step in range(steps):
        for node in range(1, size + 1):
            for block in range(blocks):
                coefficient = gamma[step, block]
                if coefficient == 0.0:
                    continue
                rows.append(step * size + node - 1)
                cols.append((node - 1) * blocks + block)
                values.append(coefficient)
    spread_to_steps = sparse.csr_matrix(
        (values, (rows, cols)), shape=(steps * size, size * blocks)
    )
    return sparse.csr_matrix(spread_to_steps @ programme.spread)


def _storage_rows_free(
    programme: Programme,
    offset_applied: int,
    offset_level: int,
    columns: int,
) -> "tuple[sparse.csr_matrix, np.ndarray]":
    """C9 and C9' written against the free-gate programme's own variables.

    The recursion is the one :mod:`lexshortfall.programme` documents. What
    differs is only where the quantities live: the volume that passed a
    gate in a block is a sum of applied-flow columns, and the mean level
    of a pool over a block is a mean of level columns, so the running
    storage total is a sum of columns rather than a product with the
    response map.
    """
    response = programme.response
    scenario = programme.scenario
    size, blocks = response.size, response.blocks
    steps, per_block = response.steps, response.steps_per_block
    dt = scenario.dt_s
    lags = response.transport_lag
    span = blocks + 1
    rows = size * span

    storage = np.zeros((rows, columns))
    mean_level = np.zeros((rows, columns))
    gamma = response.delivery

    block_volume = np.array(
        [
            dt * gamma[block * per_block : (block + 1) * per_block].sum(axis=0)
            for block in range(blocks)
        ]
    )

    for pool in range(size):
        lag = lags[pool]
        net = np.zeros((blocks, columns))
        for block in range(blocks):
            window = np.arange(block * per_block, (block + 1) * per_block)
            arrived = window - lag
            arrived = arrived[arrived >= 0]
            for step in arrived:
                net[block, offset_applied + step * size + pool] += (
                    CONVEYANCE_EFFICIENCY * dt
                )
            if pool >= 1:
                for step in window:
                    net[block, offset_applied + step * size + (pool - 1)] -= dt
        for order, user in enumerate(scenario.users):
            if user.node - 1 != pool:
                continue
            columns_of_user = slice(order * blocks, (order + 1) * blocks)
            for block in range(blocks):
                net[block, columns_of_user] -= block_volume[block]
        running = np.zeros(columns)
        for block in range(blocks):
            storage[pool * span + block] = running
            running = running + net[block]
        storage[pool * span + blocks] = running
        for block in range(span):
            first = min(block * per_block, steps - per_block)
            for step in range(first, first + per_block):
                mean_level[pool * span + block, offset_level + step * size + pool] += (
                    1.0 / per_block
                )

    area = np.array(response.storage_area)
    pools = scenario.network.reaches
    nominal_storage = area * np.array([reach.pool.target_level_m for reach in pools])
    full_storage = area * np.array([reach.pool.canal_depth_m for reach in pools])
    reconcile = storage - np.repeat(area, span)[:, None] * mean_level
    epsilon = np.repeat(area * scenario.limits.band_tolerance_m, span)

    a_ub = sparse.csr_matrix(
        np.vstack([storage, -storage, reconcile, -reconcile])
    )
    b_ub = np.concatenate(
        [
            np.repeat(full_storage - nominal_storage, span),
            np.repeat(nominal_storage, span),
            epsilon,
            epsilon,
        ]
    )
    return a_ub, b_ub


def free_gate_programme(programme: Programme, plant: CanalPlant) -> FreeGatePlant:
    """Write the same experiment down with the gate commands set free.

    The rows that only involve the order - the delivered flow staying
    non-negative, the volume budget and the source restriction - are
    taken from the substituted programme unchanged, and the fraction is
    the same Eq. (1) fraction with the same cap, so the two differ in the
    controller and in nothing else. The rows that involved the controller
    are replaced: the conveyance limit and the level band become bounds
    on their own variables, the travel rate becomes a row on consecutive
    commands, and the plant becomes the two recursions above.
    """
    scenario = programme.scenario
    if scenario.network.size != programme.response.size:
        raise UpperBoundError("the scenario and the response map disagree on the size")
    if plant.size != scenario.network.size:
        raise UpperBoundError("the plant and the scenario disagree on the size")

    steps, size = programme.steps, programme.response.size
    blocks, n_users = programme.blocks, scenario.n_users
    n_orders = n_users * blocks
    grid = steps * size
    # One level more than there are steps: the one the run ends with.
    level_grid = (steps + 1) * size

    offset_command = n_orders
    offset_applied = offset_command + grid
    offset_level = offset_applied + grid
    columns = offset_level + level_grid

    # --- the rows that do not mention the controller ----------------------
    keep = {
        "C2 delivered flow non-negative",
        "C3 volume budget",
        "C8 source availability",
    }
    first = 0
    order_only, order_values, counts = [], [], {}
    for name, rows in programme.row_counts.items():
        last = first + rows
        if name in keep and rows:
            order_only.append(programme.ratio.a_ub[first:last])
            order_values.append(programme.ratio.b_ub[first:last])
            counts[name] = rows
        first = last
    if first != programme.ratio.a_ub.shape[0]:
        raise UpperBoundError("the row counts do not add up to the programme's rows")

    blocks_ub = [
        sparse.hstack([piece, sparse.csr_matrix((piece.shape[0], columns - n_orders))])
        for piece in order_only
    ]
    values_ub = list(order_values)

    # --- C6: no gate moves faster than it can -----------------------------
    #
    # On the applied flow and over every step, which is what the
    # substituted programme bounds. Written on the command instead - as it
    # was - this is the tighter constraint by a factor of several, because
    # the command swings far harder than the water does, and a bound whose
    # feasible set is *smaller* than the closed loop's is not a bound at
    # all: the closed loop's own answer falls outside it.
    warm = scenario.limits.warm_up_steps
    if warm >= steps:
        raise UpperBoundError(
            f"a warm-up of {warm} steps leaves nothing of a {steps}-step run"
        )
    travel = np.asarray(scenario.limits.travel_rate_m3_s, dtype=float)
    rows, cols, values = [], [], []
    limits = []
    row = 0
    for step in range(1, steps):
        for node in range(1, size + 1):
            for sign in (1.0, -1.0):
                rows.extend([row, row])
                cols.extend(
                    [
                        _index(offset_applied, step, node, size),
                        _index(offset_applied, step - 1, node, size),
                    ]
                )
                values.extend([sign, -sign])
                limits.append(travel[node - 1])
                row += 1
    if row:
        blocks_ub.append(sparse.csr_matrix((values, (rows, cols)), shape=(row, columns)))
        values_ub.append(np.array(limits))
    counts["C6 gate travel rate"] = row

    a_ub = sparse.vstack(blocks_ub, format="csr")
    b_ub = np.concatenate(values_ub)

    # --- the plant, as equalities -----------------------------------------
    offtake = _offtake_rows(programme)
    filter_a, filter_b = _filter_rows(
        plant.filter_spec, steps, size, offset_command, offset_applied, columns
    )
    pool_a, pool_b = _pool_rows(
        programme, plant, offtake, offset_applied, offset_level, columns
    )
    a_eq = sparse.vstack([filter_a, pool_a], format="csr")
    b_eq = np.concatenate([filter_b, pool_b])

    # --- bounds: C1 and C4 on the order, C5, C5' and C7 on their own ------
    #
    # Each of the three is a bound here rather than a row, because the
    # quantity it limits is a variable of this programme instead of an
    # affine function of the order. The warm-up reaches C7 and nothing
    # else, exactly as it does in the substituted programme: a gate that
    # cannot pass the water cannot pass it in the first quarter of an hour
    # either, and a bound that disagreed with its counterpart would make
    # this a bound on a different problem. The band covers every level from
    # the end of the warm-up to the horizon, the K+1-th included, as C7 does
    # in the substituted programme.
    command_bounds = scenario.limits.command_bounds
    flow_bounds = scenario.limits.flow_bounds
    band = scenario.limits.level_band_m
    bounds: list[tuple[float | None, float | None]] = list(programme.ratio.bounds)
    for step in range(steps):
        for node in range(1, size + 1):
            bounds.append(command_bounds[node - 1])
    for step in range(steps):
        for node in range(1, size + 1):
            bounds.append(flow_bounds[node - 1])
    for step in range(steps + 1):
        for node in range(1, size + 1):
            bounds.append((None, None) if step < warm else band[node - 1])

    # --- C9 and C9': the storage state, in this programme's variables -----
    #
    # The substituted programme has to write these as affine functions of
    # the order; here the applied flows and the levels are variables, so
    # the same two families are a straight linear combination of columns.
    # They belong here for the same reason every other physical row does:
    # M1 is a bound only if its feasible set contains the closed loop's,
    # and a set that has dropped a constraint the closed loop obeys is a
    # larger set that answers a different question.
    storage_a, storage_b = _storage_rows_free(
        programme, offset_applied, offset_level, columns
    )
    a_ub = sparse.vstack([a_ub, storage_a], format="csr")
    b_ub = np.concatenate([b_ub, storage_b])
    counts["C9 pool storage between empty and full"] = storage_a.shape[0] // 2
    counts["C9' storage agrees with the level"] = storage_a.shape[0] // 2

    ratio_rows = sparse.hstack(
        [programme.ratio.ratio_rows, sparse.csr_matrix((n_users, columns - n_orders))],
        format="csr",
    )
    free = RatioProgramme(
        n_vars=columns,
        a_ub=a_ub,
        b_ub=b_ub,
        ratio_rows=ratio_rows,
        ratio_offset=programme.ratio.ratio_offset,
        weights=programme.ratio.weights,
        names=programme.ratio.names,
        bounds=tuple(bounds),
        a_eq=a_eq,
        b_eq=b_eq,
        cap=programme.ratio.cap,
    )
    return FreeGatePlant(
        ratio=free,
        steps=steps,
        size=size,
        blocks=blocks,
        n_users=n_users,
        offset_command=offset_command,
        offset_applied=offset_applied,
        offset_level=offset_level,
    )


def order_only_programme(programme: Programme) -> RatioProgramme:
    """M0: the schedule and the water, with the canal taken out.

    What is kept is the family O of the paper: the bounds C1 and C4 on the
    schedule, and the rows C2 (no reverse flow through an offtake), C3 (the
    release budget) and C8 (the source). The filter stays, because it is
    inside the delivery operator that maps a schedule to delivered flow;
    the windows stay, because they are inside the fraction. Everything that
    mentions a gate, a level, a pool's storage or the control law is gone.

    Nothing is rebuilt. Every row kept here is the substituted programme's
    own row, sliced out by its family's name, in the same columns. So
    ``Z`` is a subset of ``Z0`` by construction - each row of ``Z0`` is a
    row of ``Z`` - and the containment needs no test to be true; the test
    that exists checks only that the slicing found the rows it names.

    What M0 answers is the first term of the three-way split of the
    worst-off user's shortfall (spelled out in :mod:`lexshortfall.verify`): how much
    of it is the source, the filter and the window, before any reach, gate
    or controller has had a say.
    """
    ratio = programme.ratio
    pieces, values = [], []
    found = set()
    first = 0
    for name, rows in programme.row_counts.items():
        last = first + rows
        if name in ORDER_ONLY_FAMILIES and rows:
            pieces.append(ratio.a_ub[first:last])
            values.append(ratio.b_ub[first:last])
            found.add(name)
        first = last
    if first != ratio.a_ub.shape[0]:
        raise UpperBoundError("the row counts do not add up to the programme's rows")
    missing = [name for name in ORDER_ONLY_FAMILIES if name not in programme.row_counts]
    if missing:
        raise UpperBoundError(f"the programme has no rows named {missing}")
    if ratio.a_eq is not None and getattr(ratio.a_eq, "shape", (0,))[0]:
        raise UpperBoundError(
            "the substituted programme carries equality rows; M0 does not know "
            "which family they belong to"
        )

    if pieces:
        a_ub = sparse.vstack(pieces, format="csr")
        b_ub = np.concatenate(values)
    else:
        a_ub = sparse.csr_matrix((0, ratio.n_vars))
        b_ub = np.zeros(0)
    return RatioProgramme(
        n_vars=ratio.n_vars,
        a_ub=a_ub,
        b_ub=b_ub,
        ratio_rows=ratio.ratio_rows,
        ratio_offset=ratio.ratio_offset,
        weights=ratio.weights,
        names=ratio.names,
        bounds=ratio.bounds,
        cap=ratio.cap,
    )

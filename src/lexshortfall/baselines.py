"""The comparisons this study's claim rests on, all on one polytope.

A fairness result is only worth as much as what it is compared against, so
every alternative here is solved over the *same* feasible set that
:mod:`lexshortfall.programme` assembles from C1 to C11. Nothing but the
objective changes between them. If the constraints differed, the numbers
would be measuring the constraints instead of the criterion, and the whole
comparison would be worthless.

Who is being compared
---------------------
========  ==================================================  ============
Code      Objective                                           Stands for
========  ==================================================  ============
B1        ``min ||z||_1``                                     ordering as
                                                              usual
B2        ``min ||z - shift(z_B1)||_1``                        the naive
                                                              fix: same
                                                              order, one
                                                              block sooner
B3        ``max sum_i r_i``                                    a forecast
                                                              correction
                                                              with no
                                                              fairness in
                                                              it
B4        lexicographic max-min, then least gate movement      this study
B5        ``min sigma(rho)``                                   the nearest
                                                              published
                                                              fairness
                                                              criterion
========  ==================================================  ============

Why B1 and B2 are projections
-----------------------------
When the source is short, "change nothing" is not an option that exists:
the users' usual draws add up to more than the canal is given, so the
zero deviation is outside the feasible set. Both naive baselines are
therefore read as the *nearest feasible schedule* to what they would have
liked to do, in the one-norm. That is the most generous reading available
to them - it hands them the best feasible version of their own idea - and
it tilts every comparison here against this study rather than for it.

The time shift, and the honest thing to say about it
----------------------------------------------------
Shifting an order that is flat in time does nothing at all. In this
study's scenario the unchanged order *is* flat - every user asks for its
usual draw across the whole window - so bringing it forward by a block
returns it unchanged, and B2 read literally would be B1 with extra steps.
``test_a_flat_order_cannot_be_brought_forward`` measures that rather than
asserting it. What B2 shifts instead is B1's own answer: the naive
operator computes its schedule the usual way and then issues it a block
early to make up for the filter's group delay. That is a real, distinct
schedule, and it is still naive - nothing in it reasons about who ends up
worst off.

Which of a criterion's optima is reported
-----------------------------------------
B4's criterion picks one vector of fractions: a lexicographic optimum over
a convex set is unique. The others need not. B1 and B2 are one-norm
projections, and a one-norm projection onto a polytope is often a whole
face rather than a point. B5 minimises a spread, which does not change
when every fraction moves up or down together, so wherever its optimum can
be shifted that way the criterion is indifferent to the level; where the
spread can be brought to zero, every equal split is optimal, B4's own
included. B3's sum can tie along a face as well. Left alone, the solver
returns whichever member of the set its pivoting reaches, and nothing in
the criterion says which: on the eight-pool canal at 95% of supply the
worst-off user of B1's optimal set lies anywhere from 0.5762 to 0.9770,
and of B5's from 0.7991 to 0.9770 (``scripts/check_baseline_optima.py``).

So each of them is reported by one declared member of its own optimal
set: the lexicographically fairest, by the same Eq. (1) fractions B4 is
judged by. That is the most generous reading of each criterion, in the
same spirit as reading B1 and B2 as projections, and it tilts every
comparison against this study. Two consequences are properties, not
findings. No alternative can come out ahead of B4, because each optimal
set lies inside the feasible set B4 is lexicographically optimal over. And
an alternative equals B4 exactly when B4's fractions can be reached inside
that alternative's optimal set, which the comparison then reports as a
tie. The whole range of the worst-off fraction over the optimal set is
reported beside the chosen member, as ``detail["worst_range"]``, with what
the solver's first pick gave, so a reader sees how much the criterion
itself leaves open.

Standard deviation as a criterion
---------------------------------
B5 is Fan et al. (2023), *Water Resources Management* 37:1341-1365, whose
second objective is the standard deviation of the ratio of water actually
delivered to water demanded. That ratio is this study's ``rho_i``, the
fraction before the cap of Eq. (1), exactly as they define it: nothing is
done to water beyond the demand. B5 minimises its spread over the same
feasible set as every other alternative. The fractions B5 is *reported*
by are Eq. (1)'s, as everybody's are; wherever no user receives more than
it asked for the two spreads are one number, and the result says which
users, if any, did. Minimising a spread can be done two ways - by lifting
the bottom, or by pulling the top down - and only the first of those is
what fairness is usually taken to mean. Whether the second one actually
happens on this canal is a question with a number for an answer, which is
why B5 is here and not merely discussed.

Its objective is quadratic and the feasible set is a polytope, so it is
solved by Frank-Wolfe: one linear programme per iteration over the very
same polytope, with an exact line search available in closed form because
the objective is a quadratic. Each iteration also re-mixes the schedules
found so far - a quadratic in as many variables as there are schedules,
which is free next to the linear programme and cuts the run from hundreds
of them to tens. The iteration count and the gap actually reached are
reported with the answer, never assumed, and the gap is a real bound: it
is computed from the schedule in hand and a vertex of the real polytope,
so it stays honest however the schedule was arrived at.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from lexshortfall.config import LP_METHOD, LP_OPTIONS
from lexshortfall.leximin import (
    LeximinError,
    RatioProgramme,
    SolverFailure,
    SolverLimit,
    SolverUndecided,
    TieBreak,
    max_min_level,
    pad_tie_break,
    refine,
    solve_leximin,
    run_linprog,
    solve_utilitarian,
)
from lexshortfall.plant import CanalPlant
from lexshortfall.programme import Programme, movement_tie_break
from lexshortfall.upperbound import free_gate_programme, order_only_programme

__all__ = [
    "BaselineError",
    "BaselineResult",
    "CODES",
    "spread",
    "true_ratios",
    "brought_forward",
    "l1_nearest",
    "unchanged_order",
    "time_shift",
    "utilitarian",
    "leximin",
    "min_spread",
    "upper_bound",
    "upper_bound_level",
    "source_bound",
    "solve_all",
    "OptimalSet",
    "l1_optimal_set",
    "sum_optimal_set",
    "shape_optimal_set",
    "worst_range",
    "fairest_in",
]


class BaselineError(RuntimeError):
    """Raised when a baseline cannot be solved on this polytope.

    Every case means the point is infeasible or the solver failed, and
    both are answers the caller has to see: an infeasible point is where
    the certificate speaks, not where a number gets invented.
    """


#: The order the results table reports them in.
CODES = ("B1", "B2", "B3", "B4", "B5", "M1", "M0")

_NAMES = {
    "B1": "ordering as usual",
    "B2": "the same order, one block sooner",
    "B3": "utilitarian",
    "B4": "lexicographic max-min",
    "B5": "least spread of fractions",
    "M1": "free gates, an upper bound",
    "M0": "schedule and source only, an upper bound on M1",
}


# ---------------------------------------------------------------------------
# Reading a schedule
# ---------------------------------------------------------------------------


def true_ratios(ratio: RatioProgramme, z: np.ndarray) -> np.ndarray:
    """What each user actually received, as a fraction of what it asked.

    Eq. (1), ``min{rho_i, cap}``: water beyond a request counts as the
    request filled and as nothing more. The weighted fraction the
    lexicographic procedure maximises is this divided by the user's
    priority weight, so a weight below one lifts it above the real thing.
    Fulfilment is always read from this one.
    """
    return ratio.fractions_at(np.asarray(z, dtype=float))


def spread(ratios: np.ndarray) -> float:
    """Standard deviation of the fractions, as Fan et al. (2023) define it.

    Their equations (10) and (11) divide by the number of terms, not by
    one less than it, so this is the population standard deviation and
    not the sample one. The difference is small and the point of quoting
    a competitor's number is that it is theirs.
    """
    values = np.asarray(ratios, dtype=float).ravel()
    if values.size == 0:
        raise BaselineError("a spread over no users is not a number")
    return float(np.sqrt(np.mean((values - values.mean()) ** 2)))


@dataclass(frozen=True)
class BaselineResult:
    """One alternative, solved, with everything needed to report it."""

    code: str
    name: str
    z: np.ndarray
    ratios: np.ndarray
    weighted: np.ndarray
    n_programmes: int
    objective: float
    detail: dict = field(default_factory=dict)

    @property
    def worst(self) -> float:
        return float(self.ratios.min())

    @property
    def total(self) -> float:
        return float(self.ratios.sum())

    @property
    def spread(self) -> float:
        return spread(self.ratios)

    @property
    def fulfilled(self) -> bool:
        return bool(np.all(self.ratios >= 1.0 - 1.0e-6))

    def line(self) -> str:
        return (
            f"{self.code} {self.name}: worst {self.worst:.4f}, total "
            f"{self.total:.4f}, spread {self.spread:.4f}, "
            f"{self.n_programmes} programmes"
        )


def _result(
    code: str,
    ratio: RatioProgramme,
    z: np.ndarray,
    n_programmes: int,
    objective: float,
    detail: dict | None = None,
) -> BaselineResult:
    z = np.asarray(z, dtype=float)
    return BaselineResult(
        code=code,
        name=_NAMES[code],
        z=z,
        ratios=true_ratios(ratio, z),
        weighted=ratio.ratios_at(z),
        n_programmes=n_programmes,
        objective=float(objective),
        detail=dict(detail or {}),
    )


# ---------------------------------------------------------------------------
# One linear programme, with the frozen settings
# ---------------------------------------------------------------------------


def _linprog(cost, a_ub, b_ub, bounds, a_eq, b_eq, what: str):
    solution, used, kind = run_linprog(cost, a_ub, b_ub, bounds, a_eq, b_eq)
    if kind is not None:
        # Neither algorithm decided. Not an infeasible point, and not to be
        # written down as one - see lexshortfall.leximin.SolverUndecided.
        error = kind(
            f"{what}: neither algorithm decided; {used} returned status "
            f"{solution.status} ({solution.message.strip()})"
        )
        error.status = int(solution.status)
        error.method = used
        raise error
    solution.solver_method = used
    if not solution.success:
        raise BaselineError(
            f"{what}: the solver returned status {solution.status} "
            f"({solution.message.strip()})"
        )
    return solution


def _widen(ratio: RatioProgramme, extra: int):
    """The same programme with *extra* auxiliary columns appended."""
    pad_ub = sparse.csr_matrix((ratio.a_ub.shape[0], extra))
    a_ub = sparse.hstack([ratio.a_ub, pad_ub], format="csr")
    a_eq = b_eq = None
    if ratio.a_eq is not None:
        a_eq = sparse.hstack(
            [ratio.a_eq, sparse.csr_matrix((ratio.a_eq.shape[0], extra))], format="csr"
        )
        b_eq = ratio.b_eq
    return a_ub, ratio.b_ub, a_eq, b_eq


# ---------------------------------------------------------------------------
# Which of a criterion's optima is reported
# ---------------------------------------------------------------------------

#: Slack on a criterion's own optimum when its optimal set is written down
#: as a polytope. Relative, with a floor: the optimum comes out of a solver
#: whose feasibility tolerance is 1e-9, and a set drawn exactly at it could
#: be refused by the same rounding that produced it.
OPTIMUM_SLACK_REL = 1.0e-8
OPTIMUM_SLACK_ABS = 1.0e-9


def _slack(value: float, factor: float = 1.0) -> float:
    return factor * (OPTIMUM_SLACK_REL * max(1.0, abs(float(value))) + OPTIMUM_SLACK_ABS)


#: How far an optimal set may be widened, as multiples of the frozen slack,
#: when the solver calls it empty. See :func:`_fairest_member`.
SLACK_RETRIES = (1.0, 10.0, 100.0)


@dataclass(frozen=True)
class OptimalSet:
    """Every schedule one criterion rates as optimal, written as a polytope.

    ``ratio`` is over ``[z, aux]``: the programme's own ``n_vars`` variables
    first, then whatever auxiliary columns the set needs. Its fractions are
    the programme's Eq. (1) fractions of ``z`` alone, so a lexicographic
    solve over it judges the set's members exactly as B4 is judged.
    """

    ratio: RatioProgramme
    n_vars: int
    rule: str

    @property
    def n_aux(self) -> int:
        return self.ratio.n_vars - self.n_vars

    def schedule(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float)[: self.n_vars]


def _optimal_set(
    ratio, a_extra, b_extra, bounds_aux, rule: str, a_same=None, b_same=None
) -> OptimalSet:
    """The programme's own rows over ``[z, aux]``, and the rows of the set.

    ``a_extra @ [z, aux] <= b_extra`` and, when given,
    ``a_same @ [z, aux] == b_same``.
    """
    n_aux = len(bounds_aux)
    width = ratio.n_vars + n_aux
    blocks = [sparse.hstack([ratio.a_ub, sparse.csr_matrix((ratio.a_ub.shape[0], n_aux))])]
    values = [ratio.b_ub]
    if a_extra is not None:
        blocks.append(sparse.csr_matrix(a_extra))
        values.append(np.asarray(b_extra, dtype=float))
    a_ub = sparse.vstack(blocks, format="csr")
    equal, equal_values = [], []
    if ratio.a_eq is not None:
        equal.append(
            sparse.hstack([ratio.a_eq, sparse.csr_matrix((ratio.a_eq.shape[0], n_aux))])
        )
        equal_values.append(ratio.b_eq)
    if a_same is not None:
        equal.append(sparse.csr_matrix(a_same))
        equal_values.append(np.asarray(b_same, dtype=float))
    a_eq = sparse.vstack(equal, format="csr") if equal else None
    b_eq = np.concatenate(equal_values) if equal else None
    if a_eq is not None and a_eq.shape[1] != width:
        raise BaselineError("an optimal set's equality rows have the wrong width")
    return OptimalSet(
        ratio=RatioProgramme(
            n_vars=width,
            a_ub=a_ub,
            b_ub=np.concatenate(values),
            ratio_rows=sparse.hstack(
                [sparse.csr_matrix(ratio.ratio_rows), sparse.csr_matrix((ratio.n_users, n_aux))],
                format="csr",
            ),
            ratio_offset=ratio.ratio_offset,
            weights=ratio.weights,
            names=ratio.names,
            bounds=(*ratio.bounds, *bounds_aux),
            a_eq=a_eq,
            b_eq=b_eq,
            cap=ratio.cap,
        ),
        n_vars=ratio.n_vars,
        rule=rule,
    )


def l1_optimal_set(
    ratio: RatioProgramme, target, distance: float, factor: float = 1.0
) -> OptimalSet:
    """B1 and B2: every feasible schedule as near to ``target`` as the nearest.

    ``aux`` holds one column per variable above ``|z - target|``, and their
    sum is held to the least distance found, with :func:`_slack` to spare.
    """
    m = ratio.n_vars
    goal = np.asarray(target, dtype=float).ravel()
    radius = float(distance) + _slack(distance, factor)
    eye = sparse.identity(m, format="csr")
    a_extra = sparse.vstack(
        [
            sparse.hstack([eye, -eye]),
            sparse.hstack([-eye, -eye]),
            sparse.hstack([sparse.csr_matrix((1, m)), np.ones((1, m))]),
        ],
        format="csr",
    )
    return _optimal_set(
        ratio,
        a_extra,
        np.concatenate([goal, -goal, [radius]]),
        ((0.0, None),) * m,
        f"one-norm distance to the target at most {radius:.12g}",
    )


def sum_optimal_set(ratio: RatioProgramme, best: float, factor: float = 1.0) -> OptimalSet:
    """B3: every feasible schedule whose weighted Eq. (1) sum is the best.

    ``aux`` is one ``s_i <= min{rho_i, cap}`` per user, the same lift the
    sum is maximised through, and ``sum_i s_i / w_i`` is held to the best
    sum found, with :func:`_slack` to spare.
    """
    n, m = ratio.n_users, ratio.n_vars
    floor = float(best) - _slack(best, factor)
    a_extra = sparse.vstack(
        [
            sparse.hstack([-sparse.csr_matrix(ratio.ratio_rows), sparse.identity(n)]),
            sparse.hstack(
                [sparse.csr_matrix((1, m)), -(1.0 / np.asarray(ratio.weights)).reshape(1, n)]
            ),
        ],
        format="csr",
    )
    return _optimal_set(
        ratio,
        a_extra,
        np.concatenate([ratio.ratio_offset, [-floor]]),
        ((None, ratio.cap),) * n,
        f"weighted sum of the fractions at least {floor:.12g}",
    )


def shape_optimal_set(ratio: RatioProgramme, rho) -> OptimalSet:
    """B5: every feasible schedule whose ``rho`` has this shape, at any level.

    The squared spread is a strictly convex function of ``rho`` less its
    mean, so the least-spread shape is unique and the whole optimal set is
    that shape shifted by a common amount ``t``, the one auxiliary column:
    ``rho(z) - t = shape``, as equalities. The shape given is the one the
    iteration stopped at, which is the optimal shape to within the
    iteration's tolerance; every member of the set has exactly its spread.

    Equalities and not a band of two inequalities: a band thin enough to
    mean "the same shape" is thin enough for the solver's rounding to call
    it empty, which is what the first version of this did.
    """
    n = ratio.n_users
    values = np.asarray(rho, dtype=float).ravel()
    shape = values - values.mean()
    a_same = sparse.hstack(
        [sparse.csr_matrix(ratio.ratio_rows), -np.ones((n, 1))], format="csr"
    )
    return _optimal_set(
        ratio,
        None,
        None,
        ((None, None),),
        "rho of the least-spread shape, at any common level",
        a_same=a_same,
        b_same=shape - ratio.ratio_offset,
    )


def worst_range(optimal: OptimalSet, what: str) -> tuple[float, float]:
    """Lowest and highest worst-off fraction anywhere in an optimal set.

    Unweighted and by Eq. (1), like the ``worst`` a result reports. The
    highest is one max-min programme; the lowest is every user's least
    fraction over the set, the least of those, and the cap.
    """
    ratio = optimal.ratio
    try:
        high = max_min_level(replace(ratio, weights=np.ones(ratio.n_users)))
    except LeximinError as error:
        raise BaselineError(f"{what}: {error}") from error
    rows = sparse.csr_matrix(ratio.ratio_rows)
    least = []
    for user, name in enumerate(ratio.names):
        solution = _linprog(
            rows[user].toarray().ravel(),
            ratio.a_ub,
            ratio.b_ub,
            ratio.bounds,
            ratio.a_eq,
            ratio.b_eq,
            f"{what}: least fraction of {name}",
        )
        least.append(float(solution.fun) + float(ratio.ratio_offset[user]))
    low = min(least)
    if ratio.cap is not None:
        low = min(low, float(ratio.cap))
    return low, float(high)


def fairest_in(
    optimal: OptimalSet, what: str, tie_break: TieBreak | None = None
) -> tuple[np.ndarray, tuple[float, float], int]:
    """The lexicographically fairest member of an optimal set.

    Returns its schedule, the range of the worst-off fraction over the
    whole set, and how many linear programmes both took. A ``tie_break``
    over ``[z, extra]`` picks one schedule among the fairest, as it does
    for B4.
    """
    try:
        result = solve_leximin(optimal.ratio)
        if tie_break is not None:
            result = refine(
                optimal.ratio,
                result,
                pad_tie_break(tie_break, optimal.n_vars, optimal.n_aux),
            )
    except LeximinError as error:
        raise BaselineError(f"{what}: {error}") from error
    low, high = worst_range(optimal, what)
    return optimal.schedule(result.z), (low, high), result.n_programmes + optimal.ratio.n_users + 1


def _fairest_member(build, what: str, tie_break: TieBreak | None = None):
    """:func:`fairest_in`, widening the optimal set only if the solver calls it empty.

    The set is the criterion's optimum held to within the frozen slack,
    1e-8 relative - thin enough that on some programmes the solver, asked
    to maximise a level over it, reports it infeasible although its own
    optimum lies in it. That is the last digit of the optimum, not an
    empty set. So the slack is multiplied by ten and then a hundred, and
    only when the previous width was called empty; a set that solves the
    first time is untouched, which keeps every answer that solved before
    the same. The factor used is returned and recorded with the answer.
    Anything other than "infeasible" is raised at once.
    """
    last = None
    for factor in SLACK_RETRIES:
        optimal = build(factor)
        try:
            z, worst_range_, more = fairest_in(optimal, what, tie_break)
        except BaselineError as error:
            if "infeasible" not in str(error).lower():
                raise
            last = error
            continue
        return optimal, z, worst_range_, more, factor
    raise last


def _selection(
    optimal: OptimalSet, worst_range_: tuple, first: float, factor: float = 1.0
) -> dict:
    return {
        "selection": "the lexicographically fairest of the criterion's optima",
        "optimal_set": optimal.rule,
        "worst_range": tuple(float(value) for value in worst_range_),
        "first_pick_worst": float(first),
        "optimum_slack_factor": float(factor),
    }


# ---------------------------------------------------------------------------
# B1 and B2: the nearest feasible schedule to one somebody wanted
# ---------------------------------------------------------------------------


def l1_nearest(
    ratio: RatioProgramme, target: np.ndarray | None = None, what: str = "projection"
) -> tuple[np.ndarray, float, int]:
    """The feasible schedule closest to *target* in the one-norm.

    The absolute value is linearised the usual way: one auxiliary column
    per variable, held above both ``z - target`` and ``target - z``, with
    the cost pushing it down. The one-norm rather than the two-norm
    because it keeps the whole comparison inside one linear solver, and
    because it is the reading that leaves a schedule alone wherever it can
    be left alone instead of spreading a small correction over every
    block.
    """
    n = ratio.n_vars
    goal = np.zeros(n) if target is None else np.asarray(target, dtype=float).ravel()
    if goal.size != n:
        raise BaselineError(
            f"the target has {goal.size} entries but the programme has {n} variables"
        )

    eye = sparse.identity(n, format="csr")
    base_ub, base_b, a_eq, b_eq = _widen(ratio, n)
    a_ub = sparse.vstack(
        [
            base_ub,
            sparse.hstack([eye, -eye]),
            sparse.hstack([-eye, -eye]),
        ],
        format="csr",
    )
    b_ub = np.concatenate([base_b, goal, -goal])
    cost = np.concatenate([np.zeros(n), np.ones(n)])
    bounds = (*ratio.bounds, *(((0.0, None),) * n))

    solution = _linprog(cost, a_ub, b_ub, bounds, a_eq, b_eq, what)
    return np.asarray(solution.x[:n], dtype=float), float(solution.fun), 1


def brought_forward(
    schedule: np.ndarray, n_users: int, blocks: int, blocks_early: int = 1
) -> np.ndarray:
    """Issue a schedule *blocks_early* blocks sooner than it was written.

    What falls off the end is filled with zero rather than repeated,
    because past the last block the deviation *is* zero by construction -
    every user is back to drawing its usual amount - so zero is what the
    schedule already says about that time, not an assumption added here.
    """
    if blocks_early < 0:
        raise BaselineError(f"a shift of {blocks_early} blocks goes backwards")
    table = np.asarray(schedule, dtype=float).reshape(n_users, blocks)
    shifted = np.zeros_like(table)
    if blocks_early < blocks:
        shifted[:, : blocks - blocks_early] = table[:, blocks_early:]
    return shifted.ravel()


def unchanged_order(programme: Programme) -> BaselineResult:
    """B1: the feasible schedule nearest to ordering exactly as usual.

    Nearest in the one-norm, which is often a whole face rather than one
    schedule. The fairest schedule of that face is reported, and among the
    fairest the one that moves the gates least, because B2 is built from
    this schedule and has to be built from a declared one.
    """
    ratio = programme.ratio
    first, distance, solved = l1_nearest(ratio, None, "B1 unchanged order")
    zero = np.zeros(ratio.n_vars)
    optimal, z, spread_of_worst, more, factor = _fairest_member(
        lambda f: l1_optimal_set(ratio, zero, distance, f),
        "B1",
        movement_tie_break(programme),
    )
    return _result(
        "B1",
        ratio,
        z,
        solved + more,
        distance,
        {
            "norm": "L1",
            "target": "zero deviation",
            **_selection(optimal, spread_of_worst, true_ratios(ratio, first).min(), factor),
        },
    )


def time_shift(
    programme: Programme, base: BaselineResult | None = None, blocks_early: int = 1
) -> BaselineResult:
    """B2: B1's schedule, issued a block early, then made feasible again.

    The block is not a free parameter. The filter's group delay is 11.08
    samples at one minute a sample, and an order block is fifteen minutes,
    so one block is the smallest shift an operator working in blocks can
    make, and the closest one to the delay being compensated.
    """
    if base is None:
        base = unchanged_order(programme)
    if base.code != "B1":
        raise BaselineError(f"B2 shifts B1's schedule, not {base.code}'s")

    ratio = programme.ratio
    target = brought_forward(
        base.z, programme.scenario.n_users, programme.blocks, blocks_early
    )
    first, distance, solved = l1_nearest(ratio, target, "B2 time shift")
    optimal, z, spread_of_worst, more, factor = _fairest_member(
        lambda f: l1_optimal_set(ratio, target, distance, f), "B2"
    )
    return _result(
        "B2",
        ratio,
        z,
        base.n_programmes + solved + more,
        distance,
        {
            "blocks_early": blocks_early,
            "shifted": "B1",
            "distance_from_shifted": distance,
            "shift_changed_the_target": bool(
                np.linalg.norm(target - base.z, ord=1) > 1.0e-12
            ),
            **_selection(optimal, spread_of_worst, true_ratios(ratio, first).min(), factor),
        },
    )


# ---------------------------------------------------------------------------
# B3 and B4: the two criteria being compared
# ---------------------------------------------------------------------------


def utilitarian(programme: Programme) -> BaselineResult:
    """B3: maximise the sum of the fractions and see who pays for it.

    The objective reported is the best weighted sum; the schedule reported
    is the fairest of those that reach it.
    """
    ratio = programme.ratio
    try:
        first = solve_utilitarian(ratio)
    except LeximinError as error:
        raise BaselineError(f"B3: {error}") from error
    best = float((true_ratios(ratio, first) / ratio.weights).sum())
    optimal, z, spread_of_worst, more, factor = _fairest_member(
        lambda f: sum_optimal_set(ratio, best, f), "B3"
    )
    return _result(
        "B3",
        ratio,
        z,
        1 + more,
        best,
        _selection(optimal, spread_of_worst, true_ratios(ratio, first).min(), factor),
    )


def leximin(programme: Programme, tie_break: bool = True) -> BaselineResult:
    """B4: this study - lexicographic max-min, then the smoothest of those."""
    try:
        result = solve_leximin(programme.ratio)
        if tie_break:
            result = refine(programme.ratio, result, movement_tie_break(programme))
    except LeximinError as error:
        raise BaselineError(f"B4: {error}") from error

    ratios = true_ratios(programme.ratio, result.z)
    return _result(
        "B4",
        programme.ratio,
        result.z,
        result.n_programmes,
        float(ratios.min()),
        {
            "stage_levels": result.stage_levels,
            "stage_saturated": result.stage_saturated,
            "accuracy_bound": result.accuracy_bound,
            "refined": result.refined,
            "tie_break_cost": result.tie_break_cost,
        },
    )


# ---------------------------------------------------------------------------
# M1: the bound, on its own programme
# ---------------------------------------------------------------------------


def upper_bound(
    programme: Programme,
    plant: CanalPlant,
    method: str | None = None,
    options: dict | None = None,
) -> BaselineResult:
    """M1: what the canal could deliver with a perfect control layer.

    Not a competitor and never reported as one. It frees the gate
    commands, keeping every physical limit and the filter, so the gap
    between it and this study's answer is how much of the shortfall the
    control layer is responsible for. Because the controller's own
    commands are feasible here, its optimum is never below B4's, and
    ``test_the_upper_bound_is_above_the_proposed_method`` holds it to
    that.
    """
    free = free_gate_programme(programme, plant)
    try:
        result = solve_leximin(free.ratio, method=method, options=options)
    except LeximinError as error:
        raise BaselineError(f"M1: {error}") from error

    orders = free.orders_of(result.z)
    ratios = true_ratios(programme.ratio, orders)
    return _result(
        "M1",
        programme.ratio,
        orders,
        result.n_programmes,
        float(ratios.min()),
        {
            "stage_levels": result.stage_levels,
            "stage_saturated": result.stage_saturated,
            "accuracy_bound": result.accuracy_bound,
            "n_vars": free.ratio.n_vars,
            "n_equalities": free.ratio.a_eq.shape[0],
            "method": method or LP_METHOD,
            "options": dict(options) if options else dict(LP_OPTIONS),
            "controller": "removed; filter and every physical limit kept",
        },
    )


def upper_bound_level(
    programme: Programme,
    plant: CanalPlant,
    method: str | None = None,
    options: dict | None = None,
) -> dict:
    """M1 reduced to the one number the paper actually quotes.

    The full bound solves a lexicographic programme: one stage plus a
    saturation test per user, nine programmes of five thousand variables
    each. What the paper asks of it is a single quantity - how high the
    worst-off user could have been if the control layer were perfect - and
    that is the first stage's level, with the other eight programmes
    adding only the shape of the vector behind it.

    On a programme this degenerate the difference between one solve and
    nine is the difference between a result and an afternoon, so this
    exists. It returns a dictionary and not a ``BaselineResult``, because
    it has no vector of fractions to put in one, and a result object with
    an invented vector would be worse than no result object.
    """
    free = free_gate_programme(programme, plant)
    try:
        level = max_min_level(free.ratio, method=method, options=options)
    except LeximinError as error:
        raise BaselineError(f"M1: {error}") from error
    return {
        "status": "level only",
        "code": "M1",
        "name": _NAMES["M1"],
        "worst": float(level),
        "n_programmes": 1,
        "detail": {
            "what": "the first lexicographic stage; no vector of fractions",
            "n_vars": free.ratio.n_vars,
            "n_equalities": free.ratio.a_eq.shape[0],
            "method": method or LP_METHOD,
            "options": dict(options) if options else dict(LP_OPTIONS),
        },
    }


# ---------------------------------------------------------------------------
# B5: the competing fairness criterion
# ---------------------------------------------------------------------------


def _centre(values: np.ndarray) -> np.ndarray:
    return values - values.mean()


def _least_spread_mixture(
    images: np.ndarray, start: np.ndarray
) -> np.ndarray | None:
    """The mixture of known schedules whose fractions spread least.

    ``images[:, j]`` is the vector of fractions that schedule ``j``
    delivers. Because the fractions are affine in the schedule, mixing
    schedules mixes their fractions, so the whole problem shrinks to a
    tiny quadratic over the simplex - one variable per schedule found so
    far, and only as many rows as there are users. Solving it is what
    makes the outer iteration finish in tens of linear programmes instead
    of hundreds.

    Returns ``None`` if the small solve fails, which the caller answers by
    taking an ordinary step instead. Nothing about correctness rests on
    this function: the gap that decides when to stop is computed from the
    schedule itself and from a vertex of the real polytope, so a bad
    mixture costs iterations and never accuracy.
    """
    centred = images - images.mean(axis=0, keepdims=True)
    hessian = centred.T @ centred / images.shape[0]
    size = images.shape[1]

    solution = minimize(
        lambda weights: float(weights @ hessian @ weights),
        start,
        jac=lambda weights: 2.0 * (hessian @ weights),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * size,
        constraints=[
            {
                "type": "eq",
                "fun": lambda weights: float(weights.sum() - 1.0),
                "jac": lambda weights: np.ones(size),
            }
        ],
        options={"maxiter": 200, "ftol": 1.0e-16},
    )
    if not solution.success:
        return None
    weights = np.clip(np.asarray(solution.x, dtype=float), 0.0, None)
    total = weights.sum()
    if total <= 0.0:
        return None
    return weights / total


def min_spread(
    programme: Programme,
    start: np.ndarray | None = None,
    max_iterations: int = 200,
    sigma_tol: float = 1.0e-6,
    corrective: bool = True,
) -> BaselineResult:
    """B5: minimise the standard deviation of ``rho``, Fan et al.'s ratio.

    On ``rho`` and not on Eq. (1)'s ``min{rho, 1}``, for two reasons that
    point the same way. It is the ratio Fan et al. define, and a
    competitor is reproduced as it was written. And ``rho`` is affine in
    the schedule, which is what makes the squared spread a convex
    quadratic: the spread of ``min{rho, 1}`` is not convex, and the gap
    below would stop bounding anything. What the result reports as its
    fractions are Eq. (1)'s, like every other alternative's; ``detail``
    carries the spread of ``rho`` the method minimised, and which users,
    if any, received more than they asked for, the only case in which the
    two spreads differ.

    The least spread fixes the *shape* of ``rho`` and not its level, so
    once the iteration has found the shape, the schedule reported is the
    fairest one with that shape (:func:`shape_optimal_set`), not the one
    the iteration happened to stop at. The iteration's own schedule is
    kept only as ``first_pick_worst``; its programmes are counted
    separately as ``frank_wolfe_programmes``.

    Frank-Wolfe, because the objective is quadratic and the feasible set
    is the polytope every other baseline uses: each iteration minimises a
    linear function over that polytope - one call to the same solver -
    and the gap that falls out is a genuine bound on how much of the
    objective is left to win, computed from the schedule in hand and a
    vertex of the real polytope.

    The plain method is correct here but slow - a few hundred linear
    programmes to settle - so each iteration also re-mixes every schedule
    found so far, which is the fully corrective variant. That inner
    problem is small enough to be free: the fractions are affine in the
    schedule, so mixing schedules mixes their fractions, and the whole
    thing becomes a quadratic in as many variables as there are schedules
    over as many rows as there are users. If it ever fails the iteration
    falls back to the ordinary step with its exact line search, which is
    available in closed form because the objective is a quadratic along
    any line.

    Squared spread is minimised rather than spread itself - the square
    root is increasing, so the minimiser is the same, and the square is
    differentiable at the point where every fraction is equal, which is
    exactly the point the method is trying to reach.

    Stopping, in the units the answer is reported in
    ------------------------------------------------
    A gap in squared spread is not a quantity anybody can read, and its
    meaning changes completely between a canal where the fractions can be
    equalised and one where they cannot. Two facts turn it into one that
    can be read. The gap bounds what is left: ``f - f* <= gap``. And a
    spread is never negative: ``f* >= 0``. Together they place the best
    reachable spread inside

        sqrt(max(0, f - gap))  <=  sigma*  <=  sqrt(f),

    and the iteration stops when that interval is narrower than
    ``sigma_tol``. What is reported is therefore not "it converged" but
    "the least spread this canal allows is this number, to within this
    much", which is a statement that survives being quoted.

    The rule also fixes the case that made the plain gap test useless:
    where the fractions can be equalised the optimum is zero, the
    gradient vanishes with it, and chasing the gap down takes hundreds of
    iterations to add digits to a number that is already zero to seven
    places. Under the interval rule that canal stops in single figures of
    iterations, with the same answer.
    """
    if max_iterations < 1:
        raise BaselineError(f"{max_iterations} iterations is not a run")
    if sigma_tol <= 0.0:
        raise BaselineError(f"a tolerance of {sigma_tol} can never be met")

    ratio = programme.ratio
    n_users = ratio.n_users
    solved = 0

    if start is None:
        z, _, solved = l1_nearest(ratio, None, "B5 starting point")
    else:
        z = np.asarray(start, dtype=float).ravel()
        if z.size != ratio.n_vars:
            raise BaselineError("the starting point has the wrong number of variables")

    # Everything the iteration touches is rho, affine in the schedule; see
    # the docstring for why not Eq. (1)'s fraction.
    def squared(vector: np.ndarray) -> float:
        centred = _centre(ratio.rho_at(vector))
        return float(centred @ centred) / n_users

    # The starting point is kept as a mixture component, so the schedule
    # can always be written as a mixture of what has been found and the
    # inner solve can never make things worse than they already are.
    schedules = [z.copy()]
    images = [ratio.rho_at(z)]
    weights = np.array([1.0])

    gap = float("inf")
    lowest = 0.0
    iterations = 0
    corrections = 0
    for iterations in range(1, max_iterations + 1):
        here = squared(z)
        centred = _centre(ratio.rho_at(z))
        gradient = (2.0 / n_users) * np.asarray(
            ratio.ratio_rows.T @ centred, dtype=float
        ).ravel()

        vertex = _linprog(
            gradient,
            ratio.a_ub,
            ratio.b_ub,
            ratio.bounds,
            ratio.a_eq,
            ratio.b_eq,
            "B5 Frank-Wolfe step",
        )
        solved += 1
        candidate = np.asarray(vertex.x, dtype=float)
        direction = candidate - z
        slope = float(gradient @ direction)
        gap = -slope
        lowest = float(np.sqrt(max(0.0, here - gap)))
        if float(np.sqrt(max(0.0, here))) - lowest <= sigma_tol:
            break

        mixed = mixture = None
        if corrective:
            schedules.append(candidate)
            images.append(ratio.rho_at(candidate))
            mixture = _least_spread_mixture(
                np.column_stack(images), np.append(weights, 0.0)
            )
            if mixture is not None:
                mixed = np.column_stack(schedules) @ mixture
        if mixed is not None and squared(mixed) <= squared(z) + 1.0e-15:
            z, weights = mixed, mixture
            corrections += 1
            continue

        # Fall back to one ordinary step, and start the mixture again from
        # where that lands so the bookkeeping keeps describing z.
        along = _centre(np.asarray(ratio.ratio_rows @ direction, dtype=float).ravel())
        curvature = float(along @ along) / n_users
        step = 1.0 if curvature <= 0.0 else min(1.0, max(0.0, -slope / (2.0 * curvature)))
        if step <= 0.0:
            break
        z = z + step * direction
        schedules, images, weights = [z.copy()], [ratio.rho_at(z)], np.array([1.0])

    reached = spread(ratio.rho_at(z))
    optimal = shape_optimal_set(ratio, ratio.rho_at(z))
    chosen, spread_of_worst, more = fairest_in(optimal, "B5")
    rho = ratio.rho_at(chosen)
    cap = ratio.cap
    over = (
        ()
        if cap is None
        else tuple(name for name, value in zip(ratio.names, rho) if value > cap + 1.0e-9)
    )
    return _result(
        "B5",
        ratio,
        chosen,
        solved + more,
        reached,
        {
            "criterion": "population standard deviation of rho, before the cap",
            "over_delivered": over,
            "frank_wolfe_programmes": solved,
            **_selection(optimal, spread_of_worst, true_ratios(ratio, z).min()),
            "iterations": iterations,
            "gap": gap,
            "sigma_bounds": (lowest, reached),
            "certified_width": reached - lowest,
            "converged": bool(reached - lowest <= sigma_tol),
            "sigma_tol": sigma_tol,
            "corrections": corrections,
            "schedules_mixed": len(schedules),
            "method": (
                "fully corrective Frank-Wolfe, exact line search as fallback"
                if corrective
                else "Frank-Wolfe, exact line search"
            ),
        },
    )


# ---------------------------------------------------------------------------
# All of them
# ---------------------------------------------------------------------------


def source_bound(programme: Programme) -> BaselineResult:
    """M0: what the source, the filter and the window alone allow.

    Not a competitor, like M1, and one level looser than it: M0 keeps only
    the rows that mention the schedule and the water it delivers (C1-C4,
    C8) and drops every reach, gate, level and storage row together with
    the control law. Because each of its rows is a row of the substituted
    programme, ``Z`` is inside its feasible set by construction, and
    because each is also a row of the free-gate programme, so is M1's.
    Its optimum therefore sits above both - a lexicographic optimum cannot
    fall when its feasible set grows - and the three levels split the
    worst-off user's shortfall into the part the water is responsible for,
    the part the canal's physical limits are, and the part the control law
    is (:mod:`lexshortfall.verify` writes the split out and bounds it).

    The programme has only the schedule's variables, so unlike M1 it is
    solved to the full lexicographic vector and not to its first stage.
    """
    loose = order_only_programme(programme)
    try:
        result = solve_leximin(loose)
    except LeximinError as error:
        raise BaselineError(f"M0: {error}") from error
    return _result(
        "M0",
        programme.ratio,
        result.z,
        result.n_programmes,
        float(true_ratios(programme.ratio, result.z).min()),
        {
            "stage_levels": result.stage_levels,
            "stage_saturated": result.stage_saturated,
            "accuracy_bound": result.accuracy_bound,
            "n_rows": int(loose.a_ub.shape[0]),
            "kept": "C1-C4 and C8; no reach, gate, level, storage or control law",
        },
    )


def solve_all(
    programme: Programme,
    codes: tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5"),
    plant: CanalPlant | None = None,
) -> dict[str, BaselineResult]:
    """Solve the named alternatives on one programme, sharing what they share.

    B2 needs B1's answer, so B1 is solved once and handed on rather than
    solved twice; B5 starts from it as well, which costs nothing and
    starts the iteration inside the feasible set. M1 is the exception: it
    is a different programme with different variables, so it needs the
    plant and is solved on its own. A baseline that cannot be solved
    raises, because at an infeasible point the answer is a certificate and
    not a row of numbers.
    """
    unknown = set(codes) - set(CODES)
    if unknown:
        raise BaselineError(f"unknown baseline codes: {sorted(unknown)}")
    if "M1" in codes and plant is None:
        raise BaselineError(
            "M1 frees the gate commands, so it needs the plant the programme "
            "was built from; pass plant=..."
        )

    answers: dict[str, BaselineResult] = {}
    first: BaselineResult | None = None
    if {"B1", "B2", "B5"} & set(codes):
        first = unchanged_order(programme)
    if "B1" in codes:
        answers["B1"] = first
    if "B2" in codes:
        answers["B2"] = time_shift(programme, first)
    if "B3" in codes:
        answers["B3"] = utilitarian(programme)
    if "B4" in codes:
        answers["B4"] = leximin(programme)
    if "B5" in codes:
        answers["B5"] = min_spread(programme, start=first.z)
    if "M1" in codes:
        answers["M1"] = upper_bound(programme, plant)
    if "M0" in codes:
        answers["M0"] = source_bound(programme)
    return {code: answers[code] for code in CODES if code in answers}

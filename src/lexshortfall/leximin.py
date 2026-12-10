"""Lexicographic max-min over a polytope.

The fairness criterion of this study is not "maximise the total" and not
"equalise everybody". It is: raise the worst-off user's delivered fraction
as high as it will go; then, without giving any of that back, raise the
second worst-off; and so on. That ordering is what stops a method from
buying a large total by abandoning one user, which is exactly what a
utilitarian objective does when water is scarce.

Why this can be solved at all
-----------------------------
The delivered volume is affine in the reshaped order, and every constraint
is linear, so the feasible set is a polytope and each user's fraction is an
affine function on it. Under those two conditions - and only under them -
the staged procedure below terminates in at most one stage per user:

    at each stage, either the level found is the best the remaining users
    can all reach, or every one of them could be raised at once, and then
    their average could too, contradicting optimality.

That argument uses convexity of the feasible set and affinity of the
fractions. If a non-convex loss model were ever substituted, the argument
fails and the loop can run forever, so ``solve_leximin`` refuses to
continue rather than spinning when a stage saturates nobody.

The cap of Eq. (1), and why it is not a row
-------------------------------------------
A user's fraction is ``r_i = min{rho_i, cap}``, where ``rho_i`` - what
arrived inside the window over what was requested - is affine. Water
delivered beyond the request is allowed and earns nothing. The minimum is
concave rather than affine, so the argument above does not reach it as it
stands. It reaches the epigraph instead: one variable ``s_i`` per user,
held by

    s_i <= rho_i(z),        s_i <= cap,

and maximised in place of ``r_i``. For any feasible ``z`` the vector
``s = min{rho(z), cap}`` is admissible, and every admissible ``s`` lies
below it component by component. A lexicographic maximum is never
improved by lowering a component, so the lifted programme and Eq. (1)
have the same optimal vector of fractions - exactly, not approximately -
while every fraction of the lifted programme is a coordinate and so
affine. A programme that carries a cap is lifted by every solver in this
module, solved, and handed back in its own variables.

What is *not* the same is the older form that wrote the cap as a row of
the model, ``rho_i <= cap``. That forbids over-delivery instead of
ignoring it, and wherever the other limits can only be met with some user
receiving more than it asked for, the row removes schedules that Eq. (1)
keeps. Its optimum is therefore never above Eq. (1)'s, and it is equal
exactly when one linear programme is feasible. :func:`with_cap_row` builds
that form and :func:`cap_row_attains` solves that programme, so the two
are compared on each instance rather than assumed to agree;
``tests/test_formulation.py`` holds both statements in place.

Determinism
-----------
Two correct runs must produce the same bytes, so:

* the saturation test walks users in index order, never in set order;
* saturated users are recorded as sorted tuples;
* the saturation tolerance is a declared constant, three orders of
  magnitude above the solver's feasibility tolerance, so a user is never
  declared saturated because of solver noise;
* the solver, its options and its version are frozen elsewhere and
  recorded with every run.

The price of the tolerance is stated with the result, and what is proved
is said apart from what is only counted. The first level does not depend
on the tolerance: it is the optimum of the first stage, and the schedule
returned keeps every user within ``eps_sat`` of a level at least that
high (Proposition 2.1 of the article). For the later levels the result
reports ``n_users * eps_sat`` as ``accuracy_bound``: the tolerances the
stages and the tie-break spend, added up. It is an account of the
procedure, not a proven bound on the distance from the true
lexicographic optimum; the article relies on the first level alone and
checks the later ones numerically.

Uniqueness
----------
At the lexicographic optimum the vector of fractions is unique, but the
decision vector that produces it usually is not: many order schedules give
the same fairness outcome, and a solver returns whichever vertex it
reaches. ``refine`` runs one further stage that picks, among all
lexicographically optimal solutions, the one minimising a caller-supplied
linear cost - in this study, total gate movement, so the schedule chosen is
also the smoothest one. That reduces the ambiguity by orders of magnitude
but does not remove it, which is why the reported results are the
fractions and the objective values rather than the schedule itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from lexshortfall.config import EPS_SAT, LP_METHOD, LP_OPTIONS

__all__ = [
    "SolverUndecided",
    "SolverLimit",
    "SolverFailure",
    "RatioProgramme",
    "TieBreak",
    "LeximinResult",
    "LeximinError",
    "solve_leximin",
    "max_min_level",
    "refine",
    "solve_utilitarian",
    "epigraph",
    "with_cap_row",
    "cap_row_attains",
    "pad_tie_break",
]


class SolverUndecided(RuntimeError):
    """The solver came back without deciding anything.

    Deliberately **not** a :class:`LeximinError`. Everything upstream reads
    a LeximinError as "this programme has no solution" and answers it with
    an infeasibility certificate. A certificate that says no schedule
    exists, when the truth is that the solver was told to stop after five
    minutes or gave up on the arithmetic, is not a weaker result - it is a
    false one, and it is false about the canal rather than about the
    software. Keeping the two in separate branches of the exception tree
    means a caller cannot confuse them by accident; it has to catch this
    one on purpose.

    Exactly one solver status means infeasible. Every other way of not
    returning an answer lands here.
    """

    #: Solver status that produced it, for the record.
    status: int = -1


class SolverLimit(SolverUndecided):
    """Stopped on a budget: a time or iteration limit. Status 1."""


class SolverFailure(SolverUndecided):
    """Stopped on the arithmetic: unbounded, or numerical trouble.

    Status 3 and status 4. The second of these is the one that matters in
    practice on a large degenerate programme: the solver has not concluded
    anything about the feasible set, it has run out of numerical room, and
    writing that down as "infeasible" would put the blame on the canal.
    """


class LeximinError(RuntimeError):
    """Raised when the staged procedure cannot proceed.

    Every case this covers means an assumption has been broken - an
    infeasible programme, a solver failure, or a stage that saturates
    nobody - and none of them may be papered over with a partial answer.
    """


@dataclass(frozen=True)
class RatioProgramme:
    """A polytope together with one fraction per user.

    The feasible set is

        a_ub @ z <= b_ub,   a_eq @ z == b_eq,   bounds[k] on z[k],

    user ``i``'s delivered fraction before any cap is the affine

        rho[i] = ratio_rows[i] @ z + ratio_offset[i],

    and its weighted fraction is

        r_tilde[i] = min{rho[i], cap} / weights[i]     if cap is set (Eq. (1)),
        r_tilde[i] = rho[i] / weights[i]               if cap is None.

    The cap applies to the unweighted fraction, because it says what
    "filled" means, and a priority weight changes how much a user counts,
    not how much it asked for. It is part of the fraction's definition and
    not a row of ``a_ub``; the module docstring says why the two differ,
    and every solver here handles it by lifting to the epigraph.
    """

    n_vars: int
    a_ub: sparse.csr_matrix
    b_ub: np.ndarray
    ratio_rows: sparse.csr_matrix
    ratio_offset: np.ndarray
    weights: np.ndarray
    names: tuple[str, ...]
    bounds: tuple[tuple[float | None, float | None], ...]
    a_eq: sparse.csr_matrix | None = None
    b_eq: np.ndarray | None = None
    cap: float | None = None

    def __post_init__(self) -> None:
        if self.a_ub.shape[1] != self.n_vars:
            raise ValueError(
                f"a_ub has {self.a_ub.shape[1]} columns but the programme has "
                f"{self.n_vars} variables"
            )
        if self.a_ub.shape[0] != self.b_ub.size:
            raise ValueError("a_ub and b_ub disagree on the number of rows")
        if self.ratio_rows.shape != (self.n_users, self.n_vars):
            raise ValueError(
                f"ratio_rows must be {(self.n_users, self.n_vars)}, "
                f"got {self.ratio_rows.shape}"
            )
        if self.ratio_offset.size != self.n_users:
            raise ValueError("ratio_offset must have one entry per user")
        if len(self.bounds) != self.n_vars:
            raise ValueError("bounds must have one entry per variable")
        if np.any(self.weights <= 0.0):
            raise ValueError(
                "weights must be strictly positive; a zero weight would make the "
                "fraction undefined rather than the user unimportant"
            )
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"user names must be unique, got {self.names}")
        if (self.a_eq is None) != (self.b_eq is None):
            raise ValueError("a_eq and b_eq must be given together or not at all")
        if self.cap is not None and not (np.isfinite(self.cap) and self.cap > 0.0):
            raise ValueError(
                f"the cap must be a positive number or None, got {self.cap}"
            )

    @property
    def n_users(self) -> int:
        return len(self.names)

    def rho_at(self, z: np.ndarray) -> np.ndarray:
        """``rho_i``: what arrived over what was requested, uncapped, unweighted.

        Affine in ``z``. Over-delivery shows here as a value above one and
        nowhere else.
        """
        return np.asarray(self.ratio_rows @ z + self.ratio_offset, dtype=float).ravel()

    def fractions_at(self, z: np.ndarray) -> np.ndarray:
        """Eq. (1): ``r_i = min{rho_i, cap}``, unweighted."""
        rho = self.rho_at(z)
        return rho if self.cap is None else np.minimum(rho, self.cap)

    def ratios_at(self, z: np.ndarray) -> np.ndarray:
        """Weighted fractions of a given decision vector, ``r_i / w_i``."""
        return self.fractions_at(z) / self.weights


@dataclass(frozen=True)
class TieBreak:
    """A linear cost used to pick one lexicographically optimal solution.

    ``n_extra`` auxiliary variables are appended to the decision vector.
    ``a_ub`` and ``b_ub`` are stated over the extended vector ``[z, extra]``
    - this is how an absolute value is linearised - and ``cost`` is the
    objective over that same extended vector.
    """

    n_extra: int
    a_ub: sparse.csr_matrix
    b_ub: np.ndarray
    cost: np.ndarray
    bounds_extra: tuple[tuple[float | None, float | None], ...]

    def __post_init__(self) -> None:
        if len(self.bounds_extra) != self.n_extra:
            raise ValueError("bounds_extra must have one entry per auxiliary variable")
        if self.a_ub.shape[0] != self.b_ub.size:
            raise ValueError("a_ub and b_ub disagree on the number of rows")


@dataclass(frozen=True)
class LeximinResult:
    """Outcome of the staged procedure.

    Attributes
    ----------
    z:
        A decision vector attaining the lexicographic optimum. Not unique;
        see the module docstring.
    ratios:
        Weighted fractions, one per user, in the programme's user order.
    stage_levels:
        The level solved for at each stage, in order.
    stage_saturated:
        The users that saturated at each stage, as sorted tuples of names.
    accuracy_bound:
        The tolerances the procedure spends: ``n_users * eps_sat`` as the
        staged procedure returns it, one stage's tolerance for each stage
        that may freeze a user early, and one tolerance more once
        :func:`refine` has run, because the tie-break holds each user only
        at its level less ``eps_sat``. An account, not a proven bound: only
        the first level is exact (the returned schedule within ``eps_sat``
        of it); see the module docstring.
    marginals:
        Shadow prices of the inequality constraints **of the first stage**
        - the programme that sets the worst-off user's level - for the
        infeasibility certificate. Non-positive by the solver's convention
        for a minimisation with ``a_ub @ z <= b_ub``.

        Which stage these come from is not a detail. A price means
        "how much would the objective move per unit of this constraint",
        and the staged procedure solves several objectives: the first
        stage raises the worst-off user, each later stage raises somebody
        already above that level, and :func:`refine` minimises gate
        movement over the fair optima. The certificate's sentence - what
        is in the way, and what a unit of it is worth - is about the
        worst-off user, so it is the first stage's duals that answer it.
        Taking the last stage's would price whatever holds the *best*-off
        user down, and taking the tie-break's would price gate movement in
        units of flow. Both were measured: ``scripts/check_duals.py``.

        For a programme with a cap they are the lifted programme's. Its
        rows begin with the programme's own, in their own order, so entry
        ``k`` still prices row ``k`` of ``a_ub``; the rows ``s_i <= rho_i``
        of the lift come next, one per user, and the stage's floors last.
    n_programmes:
        How many linear programmes were solved, for the timing protocol.
    """

    z: np.ndarray
    ratios: np.ndarray
    stage_levels: tuple[float, ...]
    stage_saturated: tuple[tuple[str, ...], ...]
    accuracy_bound: float
    marginals: np.ndarray
    n_programmes: int
    eps_sat: float
    refined: bool = False
    tie_break_cost: float | None = None
    solver: dict = field(default_factory=lambda: {"method": LP_METHOD, **dict(LP_OPTIONS)})


# ---------------------------------------------------------------------------
# Building and solving one linear programme
# ---------------------------------------------------------------------------


#: The one status that is a statement about the problem rather than the solve.
_INFEASIBLE_STATUS = 2
#: Statuses that are statements about the solve: limit, unbounded, numerical.
_UNDECIDED = {1: SolverLimit, 3: SolverFailure, 4: SolverFailure}
#: Phrases in which the solver says it did decide, through a status that
#: says it did not. See :func:`undecided_kind`.
_DECIDED_IN_MESSAGE = ("primal_status is infeasible", "model_status is infeasible")


def undecided_kind(status: int, message: str):
    """Which exception a solver result deserves, or ``None`` if it decided.

    The status code alone is not enough, and finding that out cost four
    failing tests. On scipy 1.18 a genuinely infeasible programme can come
    back as status 4 - "numerical difficulties" - because the wrapper does
    not recognise the HiGHS status that carried the verdict. The message
    still carries it: ``model_status is Unknown; primal_status is
    Infeasible``. So a status that means "did not decide" is only taken at
    face value when the message does not say otherwise.

    Matching on a message is brittle and is not pretended to be anything
    else: it is the only place the information exists, it is checked
    against the exact strings this solver produced, and
    ``test_a_verdict_hidden_in_the_message_is_still_a_verdict`` holds the
    behaviour in place if a future version changes the wording.

    The asymmetry is deliberate. Reading a real infeasibility as a solver
    failure costs a rerun. Reading a solver failure as a real infeasibility
    puts a false statement about the canal into a certificate. Only the
    first mistake is affordable, so the phrases that flip the reading are
    the ones in which the solver says *infeasible* and nothing else.
    """
    if status not in _UNDECIDED:
        return None
    lowered = (message or "").lower()
    if any(mark in lowered for mark in _DECIDED_IN_MESSAGE):
        return None
    return _UNDECIDED[status]


#: The algorithm asked when the first one comes back without a verdict.
#:
#: "The solver did not decide" is a statement about an algorithm and not
#: about a programme, so it is worth asking a second algorithm before
#: writing it down. Which second one is not a guess. Measured on the
#: points where the default stopped, one programme at a time, same
#: programme to each:
#:
#:     Q     dual simplex          interior point
#:     38%   infeasible  0.5s      infeasible  1.8s
#:     36%   no verdict 18.9s      infeasible  2.1s
#:     35%   no verdict 52.1s      infeasible  2.0s
#:     34%   infeasible  0.6s      infeasible  2.0s
#:     32%   no verdict  7.3s      infeasible  2.1s
#:
#: The interior point method reached a verdict every time, in about two
#: seconds, and agreed with the simplex wherever the simplex had one. The
#: simplex's failures are not monotone in scarcity - 38% decides, 36% does
#: not, 34% decides, 32% does not - which is the signature of degeneracy
#: in the pivoting and not of anything in the canal.
#:
#: The fallback fires only where the first algorithm produced no answer,
#: so it cannot change a number that already exists. Which algorithm
#: produced a result is recorded with it.
FALLBACK_METHOD = "highs-ipm"


def run_linprog(
    cost,
    a_ub,
    b_ub,
    bounds,
    a_eq=None,
    b_eq=None,
    method: str | None = None,
    options: dict | None = None,
):
    """Solve one LP, asking a second algorithm if the first will not decide.

    Returns the solver result together with the method that produced it,
    so that a caller can record which algorithm answered rather than
    leaving it to be inferred from the configuration.

    The three modules that solve linear programmes all come through here,
    because the reading of a solver's answer has been wrong four times and
    the cure each time was to have one place where it is read rather than
    three places that drift.
    """
    first = LP_METHOD if method is None else method
    settings = dict(LP_OPTIONS) if options is None else dict(options)
    result = linprog(
        c=cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
        bounds=bounds, method=first, options=settings,
    )
    kind = undecided_kind(result.status, result.message)
    if kind is None or first == FALLBACK_METHOD:
        return result, first, kind

    again = linprog(
        c=cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
        bounds=bounds, method=FALLBACK_METHOD, options=settings,
    )
    second = undecided_kind(again.status, again.message)
    if second is None:
        return again, FALLBACK_METHOD, None
    # Neither decided. The first algorithm's reading is kept, because it is
    # the configured one and its exception says what was actually asked.
    return result, first, kind


def _solve(
    cost: np.ndarray,
    a_ub: sparse.csr_matrix,
    b_ub: np.ndarray,
    bounds: tuple,
    a_eq: sparse.csr_matrix | None,
    b_eq: np.ndarray | None,
    what: str,
    method: str | None = None,
    options: dict | None = None,
):
    """Solve one LP with the frozen settings, or say why it could not be.

    ``method`` and ``options`` default to the frozen configuration and are
    there for the one programme that needs different ones - the free-gate
    bound, whose matrix is a hundred times the size and degenerate enough
    that the settings which serve every other programme can leave the
    simplex grinding. Whatever is used is reported with the result rather
    than left to be inferred.
    """
    result, used, kind = run_linprog(
        cost, a_ub, b_ub, bounds, a_eq, b_eq, method=method, options=options
    )
    if kind is not None:
        error = kind(
            f"{what}: neither algorithm decided; {used} returned status "
            f"{result.status} ({result.message.strip()}). This is not "
            f"infeasibility and must not be reported as any."
        )
        error.status = int(result.status)
        error.method = used
        raise error
    result.solver_method = used
    if not result.success:
        raise LeximinError(
            f"{what}: the solver returned status {result.status} "
            f"({result.message.strip()})"
        )
    return result


def _lower_bound_rows(
    programme: RatioProgramme, users: list[int], levels: np.ndarray, n_pad: int
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Rows enforcing ``r_tilde[i] >= levels[i]`` for the listed users.

    Written as ``-(ratio_rows[i] / w_i) @ z <= offset_i / w_i - level_i``
    so that everything stays in the solver's ``a_ub @ x <= b_ub`` form.
    ``n_pad`` zero columns are appended for auxiliary variables.
    """
    if not users:
        return sparse.csr_matrix((0, programme.n_vars + n_pad)), np.zeros(0)

    scale = sparse.diags(1.0 / programme.weights[users])
    rows = -(scale @ programme.ratio_rows[users, :])
    rhs = programme.ratio_offset[users] / programme.weights[users] - levels
    if n_pad:
        rows = sparse.hstack([rows, sparse.csr_matrix((len(users), n_pad))])
    return sparse.csr_matrix(rows), rhs


def _stage_programme(
    programme: RatioProgramme, active: list[int], locked: dict[int, float]
):
    """Maximise a common level for the active users, respecting locked ones.

    One auxiliary column carries the level itself, so the constraint
    ``r_tilde[i] >= lambda`` becomes a linear row like any other.
    """
    n = programme.n_vars
    pad = sparse.csr_matrix((programme.a_ub.shape[0], 1))
    blocks = [sparse.hstack([programme.a_ub, pad])]
    rhs = [programme.b_ub]

    # r_tilde[i] - lambda >= 0  for the active users
    scale = sparse.diags(1.0 / programme.weights[active])
    active_rows = sparse.hstack(
        [-(scale @ programme.ratio_rows[active, :]), np.ones((len(active), 1))]
    )
    blocks.append(sparse.csr_matrix(active_rows))
    rhs.append(programme.ratio_offset[active] / programme.weights[active])

    if locked:
        users = sorted(locked)
        rows, values = _lower_bound_rows(
            programme, users, np.array([locked[i] for i in users]), n_pad=1
        )
        blocks.append(rows)
        rhs.append(values)

    a_ub = sparse.vstack(blocks, format="csr")
    b_ub = np.concatenate(rhs)

    cost = np.zeros(n + 1)
    cost[-1] = -1.0  # maximise the level
    bounds = (*programme.bounds, (None, None))

    a_eq = b_eq = None
    if programme.a_eq is not None:
        a_eq = sparse.hstack(
            [programme.a_eq, sparse.csr_matrix((programme.a_eq.shape[0], 1))],
            format="csr",
        )
        b_eq = programme.b_eq

    return cost, a_ub, b_ub, bounds, a_eq, b_eq


def _saturation_programme(
    programme: RatioProgramme, user: int, floors: dict[int, float]
):
    """Maximise one user's fraction while nobody drops below their floor."""
    users = sorted(floors)
    rows, values = _lower_bound_rows(
        programme, users, np.array([floors[i] for i in users]), n_pad=0
    )
    a_ub = sparse.vstack([programme.a_ub, rows], format="csr")
    b_ub = np.concatenate([programme.b_ub, values])

    cost = -np.asarray(
        programme.ratio_rows[[user], :].todense()
    ).ravel() / programme.weights[user]

    return cost, a_ub, b_ub, programme.bounds, programme.a_eq, programme.b_eq


#: How far the floors of a saturation probe are lowered on its one retry,
#: as a fraction of ``eps_sat``. See :func:`_saturation_probe`.
SATURATION_BACKOFF = 1.0e-3


def _saturation_probe(
    programme: RatioProgramme,
    user: int,
    floors: dict[int, float],
    eps_sat: float,
    method: str | None = None,
    options: dict | None = None,
):
    """One saturation test, with one retry if the solver calls it infeasible.

    The floors are the stage level the solver just returned, and that level
    is only as exact as the solver's tolerance. On a thin feasible set - a
    baseline's optimal face, held to its optimum within 1e-8 - pinning every
    user at exactly that level can leave nothing the solver will accept,
    and it reports the probe infeasible although the stage that produced
    the level was feasible a moment ago. That is not infeasibility; it is
    the last digit of the level.

    So an infeasible probe is retried once, with every floor lowered by
    ``SATURATION_BACKOFF * eps_sat`` - a thousandth of the tolerance the
    saturation decision itself allows, so the decision cannot change by
    more than that. A probe that solves the first time is untouched, which
    keeps every result that solved before bit for bit the same. A probe
    that is infeasible again is infeasible, and raises as before. Returns
    the probe and how many extra programmes the retry cost.
    """
    try:
        return (
            _solve(
                *_saturation_programme(programme, user, floors),
                what="saturation test",
                method=method,
                options=options,
            ),
            0,
        )
    except LeximinError as error:
        if "infeasible" not in str(error).lower():
            raise
    lowered = {i: value - SATURATION_BACKOFF * eps_sat for i, value in floors.items()}
    return (
        _solve(
            *_saturation_programme(programme, user, lowered),
            what="saturation test (floors lowered by a thousandth of eps_sat)",
            method=method,
            options=options,
        ),
        1,
    )


# ---------------------------------------------------------------------------
# The cap of Eq. (1): the lift, the row form it replaced, and the test
# that tells them apart
# ---------------------------------------------------------------------------


def epigraph(programme: RatioProgramme) -> RatioProgramme:
    """Eq. (1) as a programme in which every fraction is affine.

    The decision vector becomes ``[z, s]``, one ``s_i`` per user, with

        s_i <= rho_i(z)    as a row:  -ratio_rows[i] @ z + s_i <= ratio_offset[i]
        s_i <= cap         as a bound, with no bound below,

    and user ``i``'s fraction in the lifted programme is ``s_i / w_i``.
    Why this is Eq. (1) exactly is in the module docstring.

    No floor is put under ``s_i``. A floor of zero would do no harm on
    this canal, where C2 keeps every delivery non-negative and so every
    ``rho_i`` too, but it would be a constraint Eq. (1) does not have, and
    on a programme whose ``rho_i`` could go negative it would change the
    answer.

    The programme's own rows come first and in their own order, so row
    ``k`` of ``a_ub`` is row ``k`` here and a dual price read off the
    lifted programme lines up with the family it belongs to.
    """
    if programme.cap is None:
        raise ValueError("a programme without a cap has nothing to lift")
    n, m = programme.n_users, programme.n_vars
    identity = sparse.identity(n, format="csr")
    a_ub = sparse.vstack(
        [
            sparse.hstack(
                [programme.a_ub, sparse.csr_matrix((programme.a_ub.shape[0], n))]
            ),
            sparse.hstack([-sparse.csr_matrix(programme.ratio_rows), identity]),
        ],
        format="csr",
    )
    a_eq = None
    if programme.a_eq is not None:
        a_eq = sparse.hstack(
            [programme.a_eq, sparse.csr_matrix((programme.a_eq.shape[0], n))],
            format="csr",
        )
    return RatioProgramme(
        n_vars=m + n,
        a_ub=a_ub,
        b_ub=np.concatenate([programme.b_ub, programme.ratio_offset]),
        ratio_rows=sparse.hstack([sparse.csr_matrix((n, m)), identity], format="csr"),
        ratio_offset=np.zeros(n),
        weights=programme.weights,
        names=programme.names,
        bounds=(*programme.bounds, *(((None, float(programme.cap)),) * n)),
        a_eq=a_eq,
        b_eq=programme.b_eq,
    )


def with_cap_row(programme: RatioProgramme) -> RatioProgramme:
    """The cap written as a row of the model, ``rho_i <= cap``.

    This is the form Eq. (1) replaced, kept so that the two can be put
    side by side on the same instance instead of being assumed to agree.
    The rows go after the programme's own, where they were when this was
    the model. What comes back carries no cap of its own, because the rows
    already are one: every schedule it admits has ``rho_i <= cap``, where
    ``min{rho_i, cap}`` and ``rho_i`` are the same number.
    """
    if programme.cap is None:
        raise ValueError("a programme without a cap has no cap to write as a row")
    return RatioProgramme(
        n_vars=programme.n_vars,
        a_ub=sparse.vstack(
            [programme.a_ub, sparse.csr_matrix(programme.ratio_rows)], format="csr"
        ),
        b_ub=np.concatenate([programme.b_ub, programme.cap - programme.ratio_offset]),
        ratio_rows=programme.ratio_rows,
        ratio_offset=programme.ratio_offset,
        weights=programme.weights,
        names=programme.names,
        bounds=programme.bounds,
        a_eq=programme.a_eq,
        b_eq=programme.b_eq,
    )


def cap_row_attains(
    programme: RatioProgramme,
    fractions: np.ndarray,
    tol: float = EPS_SAT,
    method: str | None = None,
    options: dict | None = None,
) -> bool:
    """Would the row form reach these fractions too? One linear programme.

    ``fractions`` is the unweighted Eq. (1) optimum ``s*`` of this
    programme. The question is whether

        Pi = { z feasible :  s* - tol <= rho(z) <= cap }

    is empty. If it is not, a schedule inside it is admissible for the row
    form and gives every user at least ``s*`` less ``tol``, and the row
    form can never do better than Eq. (1), so the two optima agree to
    within ``tol``. If it is empty, no schedule the row form admits reaches
    ``s*``: the row form's optimum is strictly worse, and the rows
    ``rho_i <= cap`` were costing somebody water.

    ``tol`` defaults to one saturation tolerance, the slack
    :func:`refine` gives every user, so a result that has been through the
    tie-break is asked the question it can answer.

    Raises :class:`SolverUndecided` when the solver does not decide: an
    undecided feasibility question is not a "no".
    """
    if programme.cap is None:
        raise ValueError("a programme without a cap has no row form to compare")
    target = np.asarray(fractions, dtype=float).ravel()
    if target.size != programme.n_users:
        raise ValueError(
            f"{target.size} fractions given for {programme.n_users} users"
        )
    if tol < 0.0:
        raise ValueError(f"a negative tolerance ({tol}) asks for more than s*")
    rows = sparse.csr_matrix(programme.ratio_rows)
    a_ub = sparse.vstack([programme.a_ub, rows, -rows], format="csr")
    b_ub = np.concatenate(
        [
            programme.b_ub,
            programme.cap - programme.ratio_offset,
            programme.ratio_offset - (target - tol),
        ]
    )
    result, used, kind = run_linprog(
        np.zeros(programme.n_vars),
        a_ub,
        b_ub,
        programme.bounds,
        programme.a_eq,
        programme.b_eq,
        method=method,
        options=options,
    )
    if kind is not None:
        error = kind(
            f"the row-form test: neither algorithm decided; {used} returned "
            f"status {result.status} ({result.message.strip()})"
        )
        error.status = int(result.status)
        error.method = used
        raise error
    return bool(result.success)


def pad_tie_break(tie_break: TieBreak, n_vars: int, count: int) -> TieBreak:
    """The same tie-break, with ``count`` idle columns spliced in after ``z``.

    The caller writes its rows and its cost over ``[z, extra]``, with
    ``n_vars`` columns of ``z``. A programme that carries more variables
    than ``z`` - the lift's ``s``, or the auxiliary columns that describe a
    baseline's optimal set - has the vector ``[z, new, extra]``, and the
    new columns carry no cost and appear in no row of the tie-break, so the
    schedule it picks is picked on the same grounds as before.
    """
    a = sparse.csc_matrix(tie_break.a_ub)
    if a.shape[1] != n_vars + tie_break.n_extra:
        raise ValueError(
            f"the tie-break has {a.shape[1]} columns, not {n_vars} variables "
            f"and {tie_break.n_extra} auxiliary ones"
        )
    cost = np.asarray(tie_break.cost, dtype=float).ravel()
    return TieBreak(
        n_extra=tie_break.n_extra,
        a_ub=sparse.hstack(
            [a[:, :n_vars], sparse.csc_matrix((a.shape[0], count)), a[:, n_vars:]],
            format="csr",
        ),
        b_ub=tie_break.b_ub,
        cost=np.concatenate([cost[:n_vars], np.zeros(count), cost[n_vars:]]),
        bounds_extra=tie_break.bounds_extra,
    )


def _lowered(programme: RatioProgramme, lifted: LeximinResult) -> LeximinResult:
    """A result on the epigraph, handed back in the programme's own variables.

    ``z`` loses the lift's ``s`` columns, and the fractions are recomputed
    from Eq. (1) at that ``z`` instead of being read off ``s``. ``s_i`` is
    only a lower bound on ``min{rho_i(z), cap}``: it is tight wherever the
    lexicographic order depends on it, but the fraction a user is reported
    to receive is the one the schedule delivers.
    """
    z = np.asarray(lifted.z[: programme.n_vars], dtype=float)
    return replace(lifted, z=z, ratios=programme.ratios_at(z))


# ---------------------------------------------------------------------------
# The staged procedure
# ---------------------------------------------------------------------------


def solve_leximin(
    programme: RatioProgramme,
    eps_sat: float = EPS_SAT,
    method: str | None = None,
    options: dict | None = None,
) -> LeximinResult:
    """Lexicographically maximise the vector of weighted fractions.

    A programme with a cap is solved on its epigraph and handed back in
    its own variables; see the module docstring.

    Raises
    ------
    LeximinError
        If the programme is infeasible, the solver fails, or a stage
        saturates nobody. The last of these means the convexity or
        affinity assumption has been broken, and continuing would loop
        forever.
    """
    if eps_sat <= 0.0:
        raise ValueError(f"eps_sat must be positive, got {eps_sat}")
    if programme.cap is not None:
        return _lowered(
            programme,
            solve_leximin(epigraph(programme), eps_sat, method=method, options=options),
        )

    active = list(range(programme.n_users))
    locked: dict[int, float] = {}
    levels: list[float] = []
    saturated_per_stage: list[tuple[str, ...]] = []
    solved = 0
    last_stage_result = None
    first_stage_result = None

    while active:
        if len(levels) > programme.n_users:
            raise LeximinError(
                "more stages than users; the staged procedure is not terminating"
            )

        stage = _solve(
            *_stage_programme(programme, active, locked),
            what="stage",
            method=method,
            options=options,
        )
        solved += 1
        last_stage_result = stage
        if first_stage_result is None:
            first_stage_result = stage
        level = float(stage.x[-1])
        levels.append(level)

        floors = {**locked, **{i: level for i in active}}
        saturated: list[int] = []
        for user in active:  # index order, never set order
            probe, extra = _saturation_probe(
                programme, user, floors, eps_sat, method=method, options=options
            )
            solved += 1 + extra
            # The objective of the probe is the row alone; the fraction is
            # the row plus its offset, over the weight. Comparing the one
            # against a level that means the other declared every user
            # saturated at the first stage on any programme whose
            # fractions have an offset - which is every programme written
            # in deviations from nominal operation, where the offset is
            # the fraction delivered by ordering nothing at all. The
            # staged procedure then stopped after one stage and returned
            # max-min where it promised leximin: the worst-off level was
            # right, and every level above it was whatever vertex the
            # solver happened to return.
            reachable = (
                -float(probe.fun)
                + programme.ratio_offset[user] / programme.weights[user]
            )
            if reachable <= level + eps_sat:
                saturated.append(user)

        if not saturated:
            raise LeximinError(
                f"stage {len(levels)} saturated nobody at level {level}. Every user "
                f"could be raised at once, so the level was not optimal - which can "
                f"only happen if the feasible set is not convex or a fraction is not "
                f"affine. Refusing to loop."
            )

        for user in saturated:
            locked[user] = level
            active.remove(user)
        saturated_per_stage.append(tuple(programme.names[i] for i in sorted(saturated)))

    z = np.asarray(last_stage_result.x[:-1], dtype=float)
    return LeximinResult(
        z=z,
        ratios=programme.ratios_at(z),
        stage_levels=tuple(levels),
        stage_saturated=tuple(saturated_per_stage),
        accuracy_bound=programme.n_users * eps_sat,
        # The first stage, not the last: see LeximinResult.marginals.
        marginals=np.asarray(first_stage_result.ineqlin.marginals, dtype=float),
        n_programmes=solved,
        eps_sat=eps_sat,
    )


def max_min_level(
    programme: RatioProgramme,
    method: str | None = None,
    options: dict | None = None,
) -> float:
    """The highest level every user can reach at once: one programme, no more.

    This is the first lexicographic stage and nothing after it. The full
    procedure needs one stage plus one saturation test per user, so nine
    programmes here where this needs one, and for the question "how high
    could the worst-off user have been" the other eight say nothing new:
    the answer is the first stage's level by construction.

    It is offered separately rather than as a flag on
    :func:`solve_leximin` because a partial lexicographic answer that looks
    like a whole one is exactly the sort of thing that ends up quoted as a
    whole one. This returns a number, not a schedule, so it cannot be
    mistaken for the vector of fractions.
    """
    if programme.cap is not None:
        return max_min_level(epigraph(programme), method=method, options=options)
    active = list(range(programme.n_users))
    stage = _solve(
        *_stage_programme(programme, active, {}),
        what="max-min level",
        method=method,
        options=options,
    )
    return float(stage.x[-1])


def refine(
    programme: RatioProgramme,
    result: LeximinResult,
    tie_break: TieBreak,
    method: str | None = None,
    options: dict | None = None,
) -> LeximinResult:
    """Pick one lexicographically optimal solution by a secondary cost.

    The fractions are held at the levels the staged procedure reached -
    with one saturation tolerance of slack, so the refinement cannot be
    made infeasible by the same rounding that produced those levels - and
    the caller's linear cost is minimised over what remains.

    With a cap, the floors are put on the lift's ``s_i``; since
    ``s_i <= min{rho_i, cap}``, holding ``s`` up holds Eq. (1)'s fractions
    up, and the schedule the result came from is admissible with
    ``s = min{rho, cap}`` at it, so the refinement has somewhere to start.
    """
    if programme.cap is not None:
        lifted = epigraph(programme)
        return _lowered(
            programme,
            refine(
                lifted,
                result,
                pad_tie_break(tie_break, programme.n_vars, programme.n_users),
                method=method,
                options=options,
            ),
        )
    n, m = programme.n_vars, tie_break.n_extra
    users = list(range(programme.n_users))
    floors = result.ratios - result.eps_sat

    rows, values = _lower_bound_rows(programme, users, floors, n_pad=m)
    base = sparse.hstack(
        [programme.a_ub, sparse.csr_matrix((programme.a_ub.shape[0], m))], format="csr"
    )
    a_ub = sparse.vstack([base, rows, tie_break.a_ub], format="csr")
    b_ub = np.concatenate([programme.b_ub, values, tie_break.b_ub])

    a_eq = b_eq = None
    if programme.a_eq is not None:
        a_eq = sparse.hstack(
            [programme.a_eq, sparse.csr_matrix((programme.a_eq.shape[0], m))],
            format="csr",
        )
        b_eq = programme.b_eq

    bounds = (*programme.bounds, *tie_break.bounds_extra)
    solution = _solve(
        tie_break.cost,
        a_ub,
        b_ub,
        bounds,
        a_eq,
        b_eq,
        what="tie-break stage",
        method=method,
        options=options,
    )

    z = np.asarray(solution.x[:n], dtype=float)
    return LeximinResult(
        z=z,
        ratios=programme.ratios_at(z),
        stage_levels=result.stage_levels,
        stage_saturated=result.stage_saturated,
        # One saturation tolerance more than the staged procedure's own
        # bound, because the floors above are the levels it reached less
        # exactly that: the refinement is allowed to let every user fall
        # by eps_sat, so a schedule that has been through it can be that
        # much further from the exact optimum. Carrying the staged bound
        # through unchanged under-reported the reported schedule's own
        # accuracy by one tolerance, in every result file and in the
        # article's Section 2.3.
        accuracy_bound=result.accuracy_bound + result.eps_sat,
        # Carried through rather than replaced. This programme's duals
        # price gate movement, and handing them to a certificate that
        # reports them per cubic metre per second would be a category
        # error - see LeximinResult.marginals.
        marginals=result.marginals,
        n_programmes=result.n_programmes + 1,
        eps_sat=result.eps_sat,
        refined=True,
        tie_break_cost=float(solution.fun),
    )


def solve_utilitarian(programme: RatioProgramme) -> np.ndarray:
    """Maximise the sum of the weighted fractions.

    Provided as a baseline, not as an alternative worth recommending: on a
    scarce network it buys a larger total by pushing the worst-off user
    down, which is the comparison the study exists to make.

    With a cap the sum is of Eq. (1)'s fractions, solved on the epigraph,
    so water beyond a request adds nothing to it here either.
    """
    if programme.cap is not None:
        lifted = solve_utilitarian(epigraph(programme))
        return np.asarray(lifted[: programme.n_vars], dtype=float)
    scale = sparse.diags(1.0 / programme.weights)
    cost = -np.asarray((scale @ programme.ratio_rows).sum(axis=0)).ravel()
    solution = _solve(
        cost,
        programme.a_ub,
        programme.b_ub,
        programme.bounds,
        programme.a_eq,
        programme.b_eq,
        what="utilitarian baseline",
    )
    return np.asarray(solution.x, dtype=float)

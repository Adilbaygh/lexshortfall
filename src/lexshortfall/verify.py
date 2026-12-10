"""Solver-independent bounds on the worst-off user's level.

Every number this package reports comes out of a floating-point solver, and
a floating-point solver is allowed to be slightly wrong. For most of what
the paper says that does not matter: the tables carry four decimals and the
solver's tolerances are nine orders of magnitude finer. It matters in one
place. Three nested programmes - B4 itself, the free-gate bound M1 and the
schedule-only bound M0, each a relaxation of the one before it - split the
worst-off user's shortfall into three non-negative parts,

    1 - lambda(B4) = [1 - lambda(M0)]        the water: source, filter, window
                   + [lambda(M0) - lambda(M1)]  the canal's physical limits
                   + [lambda(M1) - lambda(B4)]  the control law,

and where the paper says "the second and third parts are zero here", that
is a claim of equality between two optima. Two solver outputs agreeing to
ten digits is evidence for it; this module turns the evidence into a pair of
bounds that hold whatever the solver did.

The two bounds
--------------
* **A verified lower bound** on ``lambda(B4)``: take the schedule the solver
  returned, check every row and every bound of the programme in exact
  rational arithmetic, and if it passes, the smallest Eq. (1) fraction it
  delivers is a level some feasible schedule attains. If any row fails, by
  however little, the check says so and no lower bound is claimed.

* **A safe upper bound** on ``lambda(M0)`` (Neumaier and Shcherbina 2004,
  Math. Program. 99(2):283-296): for the first-stage programme
  ``max lambda  s.t.  A x <= b, A_eq x = b_eq, l <= x <= u``, every
  ``y >= 0`` and every ``mu`` give

      lambda <= y'b + mu'b_eq + sum_j max(r_j l_j, r_j u_j),
      r = e_lambda - A'y - A_eq'mu,

  because ``x`` is boxed. The solver's duals are only a guess at good
  multipliers; the bound is valid for *any* multipliers, so it is computed
  in exact rational arithmetic from whatever the solver returned, and a
  poor guess makes it loose but never wrong.

Since ``Z`` sits inside ``M1``'s set and ``M1``'s inside ``M0``'s - every
row M0 keeps is a row of both others, and M1 differs from B4 only in
freeing the gate commands -
``L <= lambda(B4) <= lambda(M1) <= lambda(M0) <= U``. When ``U - L`` is
below the tables' resolution, all three levels are equal to that
resolution, and the split's second and third parts are zero - proved, not
observed.

Why the level is bounded below by zero
--------------------------------------
The first-stage programme here carries ``lambda >= 0``. That is a
constraint Eq. (1) does not have, and it is harmless only because C2 keeps
every delivered flow, and so every ``rho_i``, non-negative: the schedule
the programme admits always reaches ``lambda = 0``, so the floor never
binds and the maximum is unchanged. The bound needs it because a variable
without a finite box cannot be priced.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import sparse

from lexshortfall.leximin import LeximinError, RatioProgramme, run_linprog

__all__ = [
    "VerifyError",
    "FirstStage",
    "first_stage",
    "verified_lower_level",
    "verified_first_stage",
    "safe_upper_level",
]


class VerifyError(ValueError):
    """Raised when a bound cannot be computed at all."""


@dataclass(frozen=True)
class FirstStage:
    """``max lambda`` over ``x = [z, lambda]``, written out row by row."""

    cost: np.ndarray            # minimise -lambda
    a_ub: sparse.csr_matrix
    b_ub: np.ndarray
    a_eq: sparse.csr_matrix | None
    b_eq: np.ndarray | None
    bounds: tuple
    n_schedule: int


def first_stage(ratio: RatioProgramme) -> FirstStage:
    """The first lexicographic stage of ``ratio``, with its level as a column.

    Rows, in order: the programme's own ``a_ub``; then, for each user,
    ``w_i lambda - ratio_rows[i] z <= ratio_offset[i]`` (``lambda`` below
    the weighted uncapped fraction). The cap of Eq. (1) is the upper bound
    of ``lambda``: ``lambda <= min_i cap / w_i``. Together these say
    ``lambda <= min_i min(rho_i, cap) / w_i``, which is Eq. (1)'s level.
    """
    n, m = ratio.n_users, ratio.n_vars
    weights = np.asarray(ratio.weights, dtype=float)
    own = sparse.hstack([ratio.a_ub, sparse.csr_matrix((ratio.a_ub.shape[0], 1))])
    level_rows = sparse.hstack(
        [-sparse.csr_matrix(ratio.ratio_rows), sparse.csr_matrix(weights.reshape(n, 1))]
    )
    a_ub = sparse.vstack([own, level_rows], format="csr")
    b_ub = np.concatenate([ratio.b_ub, ratio.ratio_offset])
    a_eq = b_eq = None
    if ratio.a_eq is not None:
        a_eq = sparse.hstack(
            [ratio.a_eq, sparse.csr_matrix((ratio.a_eq.shape[0], 1))], format="csr"
        )
        b_eq = np.asarray(ratio.b_eq, dtype=float)
    top = None if ratio.cap is None else float(np.min(ratio.cap / weights))
    cost = np.zeros(m + 1)
    cost[-1] = -1.0
    return FirstStage(
        cost=cost,
        a_ub=a_ub,
        b_ub=b_ub,
        a_eq=a_eq,
        b_eq=b_eq,
        bounds=(*ratio.bounds, (0.0, top)),
        n_schedule=m,
    )


# ---------------------------------------------------------------------------
# Exact arithmetic
# ---------------------------------------------------------------------------


def _q(value: float) -> Fraction:
    """A float as the rational number it is, exactly."""
    return Fraction(float(value))


def _exact_products(matrix: sparse.csr_matrix, x: list[Fraction]) -> list[Fraction]:
    matrix = sparse.csr_matrix(matrix)
    out = []
    for row in range(matrix.shape[0]):
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        total = Fraction(0)
        for k in range(start, stop):
            total += _q(matrix.data[k]) * x[matrix.indices[k]]
        out.append(total)
    return out


def _exact_transpose_products(
    matrix: sparse.csr_matrix, y: list[Fraction], columns: int
) -> list[Fraction]:
    matrix = sparse.csr_matrix(matrix)
    out = [Fraction(0)] * columns
    for row in range(matrix.shape[0]):
        if y[row] == 0:
            continue
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        for k in range(start, stop):
            out[matrix.indices[k]] += _q(matrix.data[k]) * y[row]
    return out


# ---------------------------------------------------------------------------
# The two bounds
# ---------------------------------------------------------------------------


def verified_lower_level(ratio: RatioProgramme, z: np.ndarray) -> dict:
    """Check a schedule exactly; if it is feasible, its worst level is a lower bound.

    Returns ``level`` (the smallest weighted Eq. (1) fraction of ``z``, as a
    float rounded *down*), ``feasible`` (every row and bound holds exactly),
    and ``max_violation`` (the largest amount by which any row or bound
    fails, zero when feasible). ``level`` is a lower bound on the
    programme's first-stage level only when ``feasible`` is true.
    """
    z = np.asarray(z, dtype=float)
    if z.size != ratio.n_vars:
        raise VerifyError(f"z has {z.size} entries, the programme {ratio.n_vars}")
    x = [_q(value) for value in z]

    worst = Fraction(0)
    lhs = _exact_products(ratio.a_ub, x)
    for value, rhs in zip(lhs, ratio.b_ub):
        worst = max(worst, value - _q(rhs))
    if ratio.a_eq is not None:
        lhs = _exact_products(ratio.a_eq, x)
        for value, rhs in zip(lhs, ratio.b_eq):
            worst = max(worst, abs(value - _q(rhs)))
    for value, (low, high) in zip(x, ratio.bounds):
        if low is not None:
            worst = max(worst, _q(low) - value)
        if high is not None:
            worst = max(worst, value - _q(high))

    rho = _exact_products(ratio.ratio_rows, x)
    levels = []
    for i, value in enumerate(rho):
        value += _q(ratio.ratio_offset[i])
        if ratio.cap is not None:
            value = min(value, _q(ratio.cap))
        levels.append(value / _q(ratio.weights[i]))
    level = min(levels)
    down = float(level)
    if Fraction(down) > level:
        down = float(np.nextafter(down, -np.inf))
    return {
        "level": down,
        "feasible": worst == 0,
        "max_violation": float(worst),
    }


def safe_upper_level(
    ratio: RatioProgramme,
    method: str | None = None,
    options: dict | None = None,
) -> dict:
    """A bound on the first-stage level that holds whatever the solver did.

    Solves the first stage once to get dual multipliers, clips the
    inequality multipliers at zero, and evaluates the Neumaier-Shcherbina
    bound in exact rational arithmetic. Returns ``bound`` (rounded *up* to
    a float), the solver's own ``level`` for comparison, and
    ``finite`` - false if some variable with a non-zero reduced cost has
    no finite bound in the direction that cost points, in which case no
    bound is claimed.
    """
    stage = first_stage(ratio)
    result, used, kind = run_linprog(
        stage.cost, stage.a_ub, stage.b_ub, stage.bounds, stage.a_eq, stage.b_eq,
        method=method, options=options,
    )
    if kind is not None or not result.success:
        raise LeximinError(
            f"safe upper level: the solver returned status {result.status} "
            f"({str(result.message).strip()})"
        )
    columns = stage.a_ub.shape[1]
    y = [max(Fraction(0), -_q(value)) for value in result.ineqlin.marginals]
    mu = []
    if stage.a_eq is not None:
        mu = [-_q(value) for value in result.eqlin.marginals]

    reduced = [Fraction(0)] * columns
    reduced[-1] = Fraction(1)  # the objective: +lambda
    for j, value in enumerate(_exact_transpose_products(stage.a_ub, y, columns)):
        reduced[j] -= value
    if mu:
        for j, value in enumerate(_exact_transpose_products(stage.a_eq, mu, columns)):
            reduced[j] -= value

    total = sum((yk * _q(bk) for yk, bk in zip(y, stage.b_ub) if yk), Fraction(0))
    if mu:
        total += sum((mk * _q(bk) for mk, bk in zip(mu, stage.b_eq)), Fraction(0))

    finite = True
    for r, (low, high) in zip(reduced, stage.bounds):
        if r == 0:
            continue
        end = high if r > 0 else low
        if end is None:
            finite = False
            break
        total += r * _q(end)

    if not finite:
        return {"bound": float("inf"), "level": float(-result.fun), "finite": False,
                "method": used}
    up = float(total)
    if Fraction(up) < total:
        up = float(np.nextafter(up, np.inf))
    return {"bound": up, "level": float(-result.fun), "finite": True, "method": used}


def verified_first_stage(
    ratio: RatioProgramme,
    margin: float = 1.0e-8,
    method: str | None = None,
    options: dict | None = None,
) -> dict:
    """A first-stage level that some exactly feasible schedule attains.

    A solver's optimum is feasible to its tolerance, not exactly, so the
    schedule it returns usually fails some row by 1e-12 or so, and
    :func:`verified_lower_level` rightly refuses it. Here the first stage
    is solved on a programme pulled inward by a relative ``margin`` -
    every right-hand side ``b_k`` lowered by ``margin * max(1, |b_k|)``,
    every finite, non-degenerate bound moved inward by the same rule -
    so that the solver's small violations of the pulled-in programme
    still leave the original one satisfied. The schedule is then checked
    in exact arithmetic against the *original* programme; only if it
    passes is its level returned as a lower bound. What the margin costs
    is a level lower by roughly the margin times the programme's dual
    prices, which the result reports next to the solver's own level so
    the loss can be read off.
    """
    stage = first_stage(ratio)
    b_ub = np.asarray(stage.b_ub, dtype=float)
    # A row whose every non-zero sits on a variable the bounds fix is a
    # constant: no schedule can move it, so pulling it in would make the
    # programme infeasible for no reason (C8 at the steps before any
    # announced schedule can reach the offtakes is one). Those rows are
    # left alone here and checked exactly like every other below.
    fixed = np.array(
        [low is not None and high is not None and low == high for low, high in stage.bounds]
    )
    a = sparse.csr_matrix(stage.a_ub)
    movable = np.array(
        [
            not fixed[a.indices[a.indptr[k] : a.indptr[k + 1]]].all()
            for k in range(a.shape[0])
        ]
    )
    # The pull is measured against the row's own size: |b_k| plus what its
    # coefficients can contribute over the box. A row whose coefficients
    # are tiny - the filter's impulse response in its first few lags - is
    # pulled by a tiny amount, because the solver's error on it is tiny
    # too, and a fixed pull of 1e-8 there would demand an impossible
    # schedule.
    span = max(
        [abs(v) for pair in stage.bounds for v in pair if v is not None] or [1.0]
    )
    row_size = np.asarray(abs(a).sum(axis=1)).ravel() * span
    pulled = b_ub - margin * (np.abs(b_ub) + row_size) * movable
    bounds = []
    for low, high in stage.bounds:
        if low is not None and high is not None and low == high:
            bounds.append((low, high))
            continue
        lo = None if low is None else low + margin * max(1.0, abs(low))
        hi = None if high is None else high - margin * max(1.0, abs(high))
        if lo is not None and hi is not None and lo > hi:
            lo = hi = 0.5 * (low + high)
        bounds.append((lo, hi))
    result, used, kind = run_linprog(
        stage.cost, stage.a_ub, pulled, tuple(bounds), stage.a_eq, stage.b_eq,
        method=method, options=options,
    )
    if kind is not None or not result.success:
        raise LeximinError(
            f"verified first stage: the pulled-in programme was not solved "
            f"(status {result.status}: {str(result.message).strip()})"
        )
    z = np.asarray(result.x[: stage.n_schedule], dtype=float)
    check = verified_lower_level(ratio, z)
    check["solver_level_pulled_in"] = float(-result.fun)
    check["margin"] = margin
    check["method"] = used
    return check

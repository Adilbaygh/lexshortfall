"""Farkas certificates: a proof, not a diagnosis, that something cannot be done.

What this module is for
-----------------------
When the programme says "no schedule fills every request" or "no schedule
exists at all", the claim rests on a solver returning *infeasible*. A
solver can be wrong about that, at the edge of its tolerances, in either
direction. Linear programming has a standard way to remove the solver from
the argument: Farkas's lemma (Farkas 1902). For a boxed system

    M z <= d,    l <= z <= u,

either some ``z`` satisfies it, or there is a vector ``y >= 0`` with

    min over the box of (M'y)'z  >  d'y,                       (*)

and never both. Such a ``y`` is a *certificate of infeasibility*: anyone
can check (*) by multiplying matrices, in exact rational arithmetic, with
no solver at all. The minimum over a box is separable -
``sum_j min(a_j l_j, a_j u_j)`` with ``a = M'y`` - so the check is a few
lines of code (:func:`check`).

That is the only thing this package calls a certificate. The older
four-part report in :mod:`lexshortfall.certificate` - who was cut, the active
rows and their prices, each user's ceiling, a weighted elastic relaxation -
is a diagnosis of a shortfall, useful and kept, but it contains no object
that proves anything.

Which certificate is returned, and when it is minimal
-----------------------------------------------------
Infeasible systems usually have many certificates. The one returned here
is a vertex of the *alternative polyhedron*

    { (y, p, q) >= 0 :  M'y - p + q = 0,   l'p - u'q - d'y = 1 },

in which ``p`` and ``q`` are the multipliers of the lower and upper bounds
written as rows. Gleeson and Ryan (1990, ORSA J. Comput. 2(1):61-63)
showed that the supports of this polyhedron's vertices are exactly the
irreducible infeasible subsystems (IIS) of the system: sets of rows and
bounds that are infeasible together, and feasible once any single one of
them is removed. When the vertex is made exact (below), the certificate
therefore also answers *which* constraints are in each other's way, with no
redundant constraint in the answer.

How the vertex is made exact
----------------------------
A simplex solver returns a basic solution, so its support is a vertex's
support, but its numbers are floating point and satisfy the equalities only
to a tolerance. The support is therefore used only as combinatorial
information: the equalities restricted to it are solved again in exact
rational arithmetic (:func:`_solve_exact`). If that system has a unique
solution and every component is positive, the solution is a vertex of the
alternative polyhedron exactly - a certificate whose margin is exactly one,
and whose support is an IIS by Gleeson and Ryan's theorem. If not, the
solver's own multipliers are checked with (*) instead. That happens on the
canal more often than not: the equalities on the support are overdetermined
(one per schedule variable, against a few dozen multipliers) and the rows
are built from the filter's response by different sums - a request row is a
window total, a source row one step - so their exact relation is lost in
the last bit of the data.

Caution: ``minimal`` holds only where ``exact_vertex`` is true
--------------------------------------------------------------
On the other certificates the flag comes from :func:`_proved_minimal`,
which drops each row and bound of the support in turn and proves the rest
feasible. That test presumes the support infeasible by itself, and nothing
checks it. A support whose restricted equations have no unique positive
solution is never an IIS - an IIS is the support of exactly one vertex,
which solves them uniquely and positively - so wherever the flag is set
without ``exact_vertex``, it is wrong: such a support can pass the test
only by being feasible by itself. On the canal that is what happens. The
restricted equations have no solution at all, and the certificate is valid
only because its exact check (*) also uses the box bounds of variables
outside the listed support, whose multipliers fell below the cut-off.

The flag is still computed this way so that the archived results stay
reproducible from this code. ``scripts/check_minimality.py`` recomputes the
status of every archived support, and the article and the tables use that
instead. A certificate that is not minimal is still a valid certificate.

What is archived is the certificate rounded to binary floating point, and
that rounded vector is checked with (*) again before it is returned. Every
binary float is an exact rational number, so the archived vector is itself
an exact certificate - one that anyone can verify from the archive alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy import sparse

from lexshortfall.leximin import run_linprog
from lexshortfall.programme import Programme, source_row_steps
from lexshortfall.upperbound import ORDER_ONLY_FAMILIES

#: The family whose rows are labelled by the step they cover rather than
#: by their index: a step of the restriction, or "before" / "after" it.
SOURCE_FAMILY = "C8 source availability"

__all__ = [
    "FarkasError",
    "System",
    "FarkasCertificate",
    "system_of",
    "check",
    "farkas",
    "proved_feasible",
    "indispensable",
]

#: The simplex method, so that the solver's answer is basic and its support
#: is a vertex's support. The interior-point method would return a point in
#: the relative interior of the optimal face, whose support is not an IIS.
VERTEX_METHOD = "highs-ds"


class FarkasError(ValueError):
    """Raised when a system cannot be written down or checked at all."""


@dataclass(frozen=True)
class System:
    """``a @ z <= b`` with box bounds, and a name for every row.

    ``labels[k]`` is the family row ``k`` belongs to - the programme's own
    family names, or ``"request <user>"`` for a row asking that a user be
    filled - and ``positions[k]`` says which row of the family it is: for
    the source family C8, the plant step it covers or ``"before"`` /
    ``"after"`` for the two period rows outside the restriction; for every
    other family, its index inside the family.
    """

    a: sparse.csr_matrix
    b: np.ndarray
    bounds: tuple
    labels: tuple
    positions: tuple
    variable_names: tuple

    def __post_init__(self) -> None:
        if self.a.shape[0] != self.b.size:
            raise FarkasError("a and b disagree on the number of rows")
        if len(self.labels) != self.b.size or len(self.positions) != self.b.size:
            raise FarkasError("every row needs a label and a position")
        if len(self.bounds) != self.a.shape[1]:
            raise FarkasError("bounds must have one entry per variable")


@dataclass(frozen=True)
class FarkasCertificate:
    """A checked certificate of infeasibility, and what its support says.

    ``minimal`` can be trusted only when ``exact_vertex`` is true; on any
    other certificate it is not a statement about the support (see the
    module docstring and ``scripts/check_minimality.py``).
    """

    valid: bool
    margin: float
    exact_vertex: bool
    rows: tuple                 # (row index, label, position, multiplier)
    bounds: tuple               # (variable index, name, "lower"/"upper", multiplier)
    families: dict = field(default_factory=dict)  # label -> number of rows
    method: str = ""
    minimal: bool = False       # an IIS only if exact_vertex; see the docstring

    @property
    def size(self) -> int:
        """How many rows and bounds the certificate combines."""
        return len(self.rows) + len(self.bounds)


# ---------------------------------------------------------------------------
# Writing the systems down
# ---------------------------------------------------------------------------


def _variable_names(programme: Programme) -> tuple:
    names = programme.ratio.names
    blocks = programme.blocks
    return tuple(f"{name} block {block}" for name in names for block in range(blocks))


def system_of(
    programme: Programme,
    *,
    order_only: bool = False,
    requests=(),
    exclude=(),
) -> System:
    """The programme's rows, optionally cut to the family O, plus requests.

    ``order_only`` keeps only the families M0 keeps (C2, C3, C8, with the
    bounds C1 and C4), so a certificate for that system names no reach,
    gate, level, storage row or control law: whatever it proves, the water,
    the filter and the schedule's own limits prove alone. Because every row
    of that system is a row of the full one, such a certificate is also a
    certificate for the full system.

    ``requests`` lists users who must be filled, ``rho_i >= 1``; ``"all"``
    asks it of everybody. With no requests the system asks only that a
    schedule exist.

    ``exclude`` names families to leave out - to ask whether a claim of
    impossibility still stands without them, which is how a family is
    shown to be indispensable rather than merely present in one
    certificate.
    """
    ratio = programme.ratio
    pieces, values, labels, positions = [], [], [], []
    source_covers = source_row_steps(programme.scenario)
    first = 0
    for name, rows in programme.row_counts.items():
        last = first + rows
        if rows and (not order_only or name in ORDER_ONLY_FAMILIES) and name not in exclude:
            pieces.append(ratio.a_ub[first:last])
            values.append(ratio.b_ub[first:last])
            labels.extend([name] * rows)
            if name == SOURCE_FAMILY and len(source_covers) == rows:
                # a step of the restriction, or "before" / "after" it
                positions.extend(source_covers)
            else:
                positions.extend(range(rows))
        first = last
    if first != ratio.a_ub.shape[0]:
        raise FarkasError("the row counts do not add up to the programme's rows")

    if isinstance(requests, str):
        if requests != "all":
            raise FarkasError(f"requests must be 'all' or a list of users, got {requests!r}")
        requests = range(ratio.n_users)
    for user in requests:
        # rho_i >= 1   as   -ratio_rows[i] z <= ratio_offset[i] - 1
        pieces.append(-sparse.csr_matrix(ratio.ratio_rows[user]))
        values.append(np.array([ratio.ratio_offset[user] - 1.0]))
        labels.append(f"request {ratio.names[user]}")
        positions.append(0)

    a = sparse.vstack(pieces, format="csr") if pieces else sparse.csr_matrix((0, ratio.n_vars))
    b = np.concatenate(values) if values else np.zeros(0)
    return System(
        a=a,
        b=b,
        bounds=tuple(ratio.bounds),
        labels=tuple(labels),
        positions=tuple(positions),
        variable_names=_variable_names(programme),
    )


# ---------------------------------------------------------------------------
# Exact arithmetic
# ---------------------------------------------------------------------------


def _q(value) -> Fraction:
    return Fraction(float(value))


def check(system: System, multipliers: dict) -> tuple[bool, Fraction]:
    """Farkas's condition (*) for row multipliers ``{row: y_row}``, exactly.

    Returns ``(valid, margin)`` with ``margin = min over the box of
    (M'y)'z - d'y``. The certificate is valid exactly when every
    multiplier is non-negative and the margin is positive. A variable whose
    coefficient in ``M'y`` is non-zero and whose bound in the direction
    that coefficient points is missing makes the minimum minus infinity;
    the certificate is then invalid.
    """
    if any(_q(value) < 0 for value in multipliers.values()):
        return False, Fraction(0)
    a = sparse.csr_matrix(system.a)
    coefficient: dict[int, Fraction] = {}
    delta = Fraction(0)
    for row, value in multipliers.items():
        y = _q(value)
        if y == 0:
            continue
        delta += y * _q(system.b[row])
        for k in range(a.indptr[row], a.indptr[row + 1]):
            j = int(a.indices[k])
            coefficient[j] = coefficient.get(j, Fraction(0)) + y * _q(a.data[k])
    minimum = Fraction(0)
    for j, value in coefficient.items():
        if value == 0:
            continue
        low, high = system.bounds[j]
        end = low if value > 0 else high
        if end is None:
            return False, Fraction(0)
        minimum += value * _q(end)
    margin = minimum - delta
    return margin > 0, margin


def _solve_exact(columns: list[dict], rhs: dict) -> list[Fraction] | None:
    """Solve ``sum_c x_c * columns[c] = rhs`` exactly; None unless unique.

    ``columns`` and ``rhs`` are sparse: dictionaries from an equation key to
    a Fraction. Gauss-Jordan elimination with exact pivots; the system is
    small (at most one more equation than the schedule has variables).
    """
    keys = sorted({key for column in columns for key in column} | set(rhs))
    index = {key: i for i, key in enumerate(keys)}
    n = len(columns)
    matrix = [[Fraction(0)] * (n + 1) for _ in keys]
    for c, column in enumerate(columns):
        for key, value in column.items():
            matrix[index[key]][c] = value
    for key, value in rhs.items():
        matrix[index[key]][n] = value

    row = 0
    pivots = []
    for c in range(n):
        pivot = next((r for r in range(row, len(matrix)) if matrix[r][c] != 0), None)
        if pivot is None:
            return None  # a free column: the solution is not unique
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        lead = matrix[row][c]
        matrix[row] = [value / lead for value in matrix[row]]
        for r in range(len(matrix)):
            if r != row and matrix[r][c] != 0:
                factor = matrix[r][c]
                matrix[r] = [x - factor * y for x, y in zip(matrix[r], matrix[row])]
        pivots.append(c)
        row += 1
    # every remaining equation must read 0 = 0
    for r in range(row, len(matrix)):
        if matrix[r][n] != 0:
            return None
    return [matrix[r][n] for r in range(n)]


# ---------------------------------------------------------------------------
# Minimality, proved piece by piece
# ---------------------------------------------------------------------------


def _strictly_feasible(system: System, rows: list[int], sides: set) -> bool:
    """Is there a point satisfying these rows and bounds with room to spare?

    Solves ``max t`` with every kept row and bound tightened by ``t`` (rows
    by ``t`` times their largest coefficient), then checks the point it
    returns against the *untightened* rows and bounds in exact arithmetic,
    requiring strict inequality everywhere. A positive ``t`` puts that much
    room between the point and every boundary, so the exact check is not at
    the mercy of the last digit. True means proved feasible; False means
    only that no such point was found.
    """
    a = sparse.csr_matrix(system.a)
    n = a.shape[1]
    kept = a[rows] if rows else sparse.csr_matrix((0, n))
    width = np.asarray(abs(kept).max(axis=1).todense()).ravel() if rows else np.zeros(0)
    width[width == 0.0] = 1.0
    blocks = [sparse.hstack([kept, sparse.csr_matrix(width.reshape(-1, 1))])]
    rhs = [system.b[rows] if rows else np.zeros(0)]
    for j, side in sorted(sides):
        low, high = system.bounds[j]
        row = np.zeros(n + 1)
        if side == "lower":
            row[j], row[-1] = -1.0, 1.0
            rhs.append(np.array([-low]))
        else:
            row[j], row[-1] = 1.0, 1.0
            rhs.append(np.array([high]))
        blocks.append(sparse.csr_matrix(row.reshape(1, -1)))
    a_ub = sparse.vstack(blocks, format="csr")
    b_ub = np.concatenate(rhs)
    cost = np.zeros(n + 1)
    cost[-1] = -1.0
    bounds = [(None, None)] * n + [(None, 1.0)]
    result, _, kind = run_linprog(cost, a_ub, b_ub, bounds)
    if kind is not None or not result.success or -result.fun <= 0.0:
        return False
    z = [_q(value) for value in result.x[:n]]
    for k in rows:
        total = Fraction(0)
        for idx in range(a.indptr[k], a.indptr[k + 1]):
            total += _q(a.data[idx]) * z[a.indices[idx]]
        if not total < _q(system.b[k]):
            return False
    for j, side in sides:
        low, high = system.bounds[j]
        if side == "lower" and not z[j] > _q(low):
            return False
        if side == "upper" and not z[j] < _q(high):
            return False
    return True


def _proved_minimal(system: System, rows: list[int], sides: set) -> bool:
    """Is every one-smaller subsystem of the support proved feasible?

    That makes the support an irreducible infeasible subsystem only if the
    support is infeasible by itself, which this function does not check
    and which the certificate proves only for an exact vertex. On a support
    that is not an exact vertex a true answer can only mean that the support
    is feasible by itself - an infeasible one would be an IIS, hence an
    exact vertex - so it proves nothing about minimality (module docstring).
    """
    for k in rows:
        if not _strictly_feasible(system, [r for r in rows if r != k], sides):
            return False
    for piece in sides:
        if not _strictly_feasible(system, rows, sides - {piece}):
            return False
    return True


# ---------------------------------------------------------------------------
# Finding a certificate
# ---------------------------------------------------------------------------


def farkas(system: System, method: str = VERTEX_METHOD) -> FarkasCertificate | None:
    """A checked Farkas certificate for ``system``, or None if none was found.

    None never means "the system is feasible" - only that no certificate
    was produced. A returned certificate with ``valid`` false is not
    returned at all: the function either proves infeasibility or says
    nothing.
    """
    m, n = system.a.shape
    if m == 0:
        return None
    a = sparse.csr_matrix(system.a)
    # Rows scaled to a unit largest coefficient for the solver's sake only;
    # the exact steps below work in the original units.
    scale = np.asarray(abs(a).max(axis=1).todense()).ravel()
    scale[scale == 0.0] = 1.0
    scaled = sparse.diags(1.0 / scale) @ a
    b_scaled = system.b / scale

    lows = np.array([np.nan if lo is None else lo for lo, _ in system.bounds])
    highs = np.array([np.nan if hi is None else hi for _, hi in system.bounds])
    has_low = ~np.isnan(lows)
    has_high = ~np.isnan(highs)

    # variables: y (m), p (n), q (n); minimise their sum (any vertex will do)
    identity = sparse.identity(n, format="csr")
    equalities = sparse.vstack(
        [
            sparse.hstack([scaled.T, -identity, identity]),
            sparse.hstack(
                [
                    sparse.csr_matrix(-b_scaled.reshape(1, m)),
                    sparse.csr_matrix(np.where(has_low, lows, 0.0).reshape(1, n)),
                    sparse.csr_matrix(-np.where(has_high, highs, 0.0).reshape(1, n)),
                ]
            ),
        ],
        format="csr",
    )
    rhs = np.zeros(n + 1)
    rhs[-1] = 1.0
    bounds = (
        [(0.0, None)] * m
        + [(0.0, None) if ok else (0.0, 0.0) for ok in has_low]
        + [(0.0, None) if ok else (0.0, 0.0) for ok in has_high]
    )
    cost = np.ones(m + 2 * n)
    result, used, kind = run_linprog(
        cost, None, None, bounds, equalities, rhs, method=method
    )
    if kind is not None or not result.success:
        return None

    x = np.asarray(result.x, dtype=float)
    y_scaled, p, q = x[:m], x[m : m + n], x[m + n :]
    y = y_scaled / scale  # back to the original rows
    largest = max(float(np.max(np.abs(x))), 1.0)
    cut = 1.0e-12 * largest
    rows_support = [k for k in range(m) if y_scaled[k] > cut]
    low_support = [j for j in range(n) if p[j] > cut]
    high_support = [j for j in range(n) if q[j] > cut]

    # --- the exact vertex on that support ---------------------------------
    columns: list[dict] = []
    for k in rows_support:
        column: dict = {}
        for idx in range(a.indptr[k], a.indptr[k + 1]):
            column[("var", int(a.indices[idx]))] = _q(a.data[idx])
        column[("margin",)] = -_q(system.b[k])
        columns.append(column)
    for j in low_support:
        columns.append({("var", j): Fraction(-1), ("margin",): _q(system.bounds[j][0])})
    for j in high_support:
        columns.append({("var", j): Fraction(1), ("margin",): -_q(system.bounds[j][1])})
    exact = _solve_exact(columns, {("margin",): Fraction(1)})
    exact_vertex = exact is not None and all(value > 0 for value in exact)

    if exact_vertex:
        multipliers_exact = exact[: len(rows_support)]
        # archive the rounded vector, and check that it is still a certificate
        rounded = {k: float(v) for k, v in zip(rows_support, multipliers_exact)}
        bound_values = [float(v) for v in exact[len(rows_support) :]]
    else:
        rounded = {k: float(y[k]) for k in rows_support}
        bound_values = [float(p[j]) for j in low_support] + [float(q[j]) for j in high_support]

    valid, margin = check(system, rounded)
    if not valid:
        return None

    margin_float = float(margin)
    if Fraction(margin_float) > margin:
        margin_float = float(np.nextafter(margin_float, -np.inf))

    families: dict[str, int] = {}
    for k in rows_support:
        families[system.labels[k]] = families.get(system.labels[k], 0) + 1
    sides = ["lower"] * len(low_support) + ["upper"] * len(high_support)
    bound_entries = [
        (j, system.variable_names[j], side, value)
        for j, side, value in zip(low_support + high_support, sides, bound_values)
    ]
    sides_support = {(j, side) for j, _, side, _ in bound_entries}
    minimal = exact_vertex or _proved_minimal(system, rows_support, sides_support)
    return FarkasCertificate(
        valid=True,
        margin=margin_float,
        exact_vertex=exact_vertex,
        minimal=minimal,
        rows=tuple(
            (k, system.labels[k], system.positions[k], rounded[k]) for k in rows_support
        ),
        bounds=tuple(bound_entries),
        families=families,
        method=used,
    )


# ---------------------------------------------------------------------------
# The other direction: a feasible point, checked exactly
# ---------------------------------------------------------------------------


def _row_sizes(a: sparse.csr_matrix, bounds) -> np.ndarray:
    span = max([abs(v) for pair in bounds for v in pair if v is not None] or [1.0])
    return np.asarray(abs(a).sum(axis=1)).ravel() * span


def proved_feasible(system: System, margin: float = 1.0e-8) -> bool:
    """A point that satisfies every row and bound of ``system``, checked exactly.

    The dual of a certificate. The system is pulled inward - every row
    whose variables are not all fixed by their bounds lowered by
    ``margin * (|b| + size of the row over the box)``, every bound that
    is not a fixed value moved inward by the same rule - and solved; the
    point is then checked against the original rows and bounds. The check
    is exact where it needs to be: a row whose floating-point slack exceeds
    a rigorous bound on the rounding error of its own evaluation is
    satisfied in exact arithmetic too; the few rows closer than that are
    evaluated in rational arithmetic. True means proved feasible; False
    means only that no point was proved.
    """
    a = sparse.csr_matrix(system.a)
    m, n = a.shape
    b = np.asarray(system.b, dtype=float)
    fixed = np.array(
        [lo is not None and hi is not None and lo == hi for lo, hi in system.bounds]
    )
    movable = np.array(
        [not fixed[a.indices[a.indptr[k] : a.indptr[k + 1]]].all() for k in range(m)]
    )
    pulled = b - margin * (np.abs(b) + _row_sizes(a, system.bounds)) * movable
    bounds = []
    for lo, hi in system.bounds:
        if lo is not None and hi is not None and lo == hi:
            bounds.append((lo, hi))
            continue
        new_lo = None if lo is None else lo + margin * max(1.0, abs(lo))
        new_hi = None if hi is None else hi - margin * max(1.0, abs(hi))
        if new_lo is not None and new_hi is not None and new_lo > new_hi:
            new_lo = new_hi = 0.5 * (lo + hi)
        bounds.append((new_lo, new_hi))
    result, _, kind = run_linprog(np.zeros(n), a, pulled, tuple(bounds))
    if kind is not None or not result.success:
        return False
    z = np.asarray(result.x, dtype=float)
    # bounds: compare exactly (floats are rationals; comparison is exact)
    for value, (lo, hi) in zip(z, system.bounds):
        if lo is not None and value < lo:
            return False
        if hi is not None and value > hi:
            return False
    # rows: float slack against a rigorous bound on the evaluation error
    # (Higham: |fl(a.z) - a.z| <= gamma_k * sum |a_j z_j|, gamma_k = k u / (1 - k u))
    lhs = a @ z
    magnitude = abs(a) @ np.abs(z)
    counts = np.diff(a.indptr)
    unit = 2.0 ** -53
    gamma = counts * unit / (1.0 - counts * unit)
    safe = (b - lhs) > 2.0 * gamma * magnitude + 4.0 * unit * np.abs(b)
    x = None
    for k in np.flatnonzero(~safe):
        if x is None:
            x = [_q(value) for value in z]
        total = Fraction(0)
        for idx in range(a.indptr[k], a.indptr[k + 1]):
            total += _q(a.data[idx]) * x[a.indices[idx]]
        if total > _q(b[k]):
            return False
    return True


def indispensable(programme: Programme, certificate: FarkasCertificate, **claim) -> list:
    """Families of the certificate without which the claim is proved false.

    For each family in the certificate's support (requests aside), the same
    system is built with that family left out; if it is then proved
    feasible, the family is indispensable - every proof of the claim must
    use it, not only this one. ``claim`` is what was passed to
    :func:`system_of` (``order_only``, ``requests``).
    """
    families = sorted(
        {label for _, label, _, _ in certificate.rows if not label.startswith("request ")}
    )
    out = []
    for family in families:
        if proved_feasible(system_of(programme, exclude={family}, **claim)):
            out.append(family)
    return out

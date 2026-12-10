#!/usr/bin/env python3
"""Which archived Farkas certificates have an irreducible support, from the archive.

Why this check exists
---------------------
Every certificate in ``results/scan`` was checked when it was found
(:func:`lexshortfall.farkas.check`, Theorem 2.4(b) of the article): its
archived multipliers, combined in exact rational arithmetic, prove the claim
over the box of all the schedule's variables. That check is what the article
relies on, and this script repeats it for every certificate.

The archive also carries a flag ``minimal``. For an exact vertex the flag
rests on Theorem 2.4(c): the equations of the alternative polyhedron
restricted to the support have a unique positive solution, so the support is
an irreducible infeasible subsystem (IIS). For every other certificate the
flag came from ``_proved_minimal``, which drops each row and bound of the
support in turn and proves the remainder feasible - a test that presumes the
support itself infeasible, which nothing checks. The flag is therefore not
used: the status of every support is recomputed here.

What is computed, for each certificate of the eleven runs
---------------------------------------------------------
1. The system the certificate was found for is rebuilt from the settings its
   record carries (the programme's digest must match the stored one) and the
   exact check (b) is repeated with the archived multipliers.
2. The equations of the alternative polyhedron restricted to the archived
   support - one per variable the support touches and one for the margin,
   with the solver's support as the only unknowns - are solved in exact
   rational arithmetic and classified: a unique positive solution (an exact
   vertex, so the support is an IIS by (c)); a unique solution that is not
   positive, a solution that is not unique, or no solution at all. In the
   last three cases the support is not an IIS, by (c): an IIS is the
   support of exactly one vertex, which is then the unique solution of these
   equations and positive. With no solution at all, Farkas's lemma (a)
   applied to the support alone says more: its rows and bounds are
   feasible by themselves.
3. For an exact vertex, the solution must agree with the archived vector to
   :data:`REPRODUCED` times the vector's largest entry. It need not agree to
   the last bit: some coefficients are computed (a reach's conveyance, a
   pool's backwater area), two machines can produce them to the last bit
   differently, and the digest compares them only to a declared precision
   (:func:`lexshortfall.certificate._canonical`).
4. With the archived multipliers, the variables whose coefficient in
   ``M'y`` is non-zero but whose bound in that direction is not in the
   support are counted, and the largest such coefficient is recorded: these
   are the bounds the exact check uses beyond the support.

:mod:`lexshortfall.farkas` still computes the flag as before, so that the
archived results stay reproducible from the code; its documentation says
which certificates the flag holds for.

Writes ``results/tables/certificates_minimality.csv``; exit status 1 if a
certificate fails the exact check, if an archived exact vertex is not
reproduced, or if a certificate the archive does not mark as an exact vertex
turns out to be one.

    python scripts/check_minimality.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.certificate import _digest  # noqa: E402
from lexshortfall.farkas import check, system_of  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from check_digests import settings_of  # noqa: E402
from run_experiments import build, make_limits, scenario_for, write_csv  # noqa: E402

RUNS = ("main", "cut2e3", "kappa125", "kappa200", "head008", "head020",
        "budget", "band010", "band025", "cap090", "cap110")

#: agreement of a re-derived exact vertex with the archived vector, relative to
#: the vector's largest entry
REPRODUCED = 1.0e-6

UNIQUE_POSITIVE = "unique positive"
UNIQUE_NOT_POSITIVE = "unique, not positive"
NOT_UNIQUE = "not unique"
INCONSISTENT = "no solution"

HEADER = [
    "run",
    "percent",
    "claim",
    "rows",
    "bounds",
    "exact_check",
    "restricted_equations",
    "support_irreducible",
    "archived_exact_vertex",
    "archived_minimal",
    "bounds_outside_support",
    "largest_coefficient_outside",
]


def proofs_of(record: dict, names: list) -> list[tuple]:
    """(claim as ``<run>_farkas.csv`` names it, options for system_of, proof)."""
    out = []
    for kind, entry in sorted((record.get("farkas") or {}).items()):
        if kind == "never_filled":
            for user, both in sorted(entry.items()):
                for part, proof in sorted(both.items()):
                    options = {"requests": [names.index(user)]}
                    if part == "order_only":
                        options["order_only"] = True
                    out.append((f"{kind}:{user}:{part}", options, proof))
        else:
            options = {}
            if kind.endswith("order_only"):
                options["order_only"] = True
            if kind.startswith("not_all_filled"):
                options["requests"] = "all"
            out.append((kind, options, entry))
    return [item for item in out if isinstance(item[2], dict) and item[2].get("found")]


def support_of(system, proof: dict) -> tuple[dict, list]:
    """Archived multipliers by row index, and the archived bounds as (j, side)."""
    where = {key: k for k, key in enumerate(zip(system.labels, system.positions, strict=True))}
    index = {name: j for j, name in enumerate(system.variable_names)}
    multipliers = {}
    for label, position, value in proof["rows"]:
        key = (label, position)
        if key not in where or where[key] in multipliers:
            raise SystemExit(f"row {key} is not a row of the rebuilt system, or repeated")
        multipliers[where[key]] = value
    sides = []
    for name, side, value in proof["bounds"]:
        if name not in index or side not in ("lower", "upper"):
            raise SystemExit(f"bound {name} {side} is not a bound of the rebuilt system")
        sides.append((index[name], side, value))
    return multipliers, sides


def restricted(columns: list[dict], rhs: dict) -> tuple[str, list | None]:
    """Solve ``sum_c x_c columns[c] = rhs`` exactly and classify the outcome.

    The same equations as :func:`lexshortfall.farkas._solve_exact`, but the
    elimination runs to the end instead of stopping at the first free
    column, so that "not unique" and "no solution" are told apart. Rows are
    kept sparse; every pivot and every comparison is exact.
    """
    equations: dict = {}
    for c, column in enumerate(columns):
        for key, value in column.items():
            if value != 0:
                equations.setdefault(key, {})[c] = value
    for key in rhs:
        equations.setdefault(key, {})
    rows = [[coefficients, rhs.get(key, Fraction(0))] for key, coefficients in equations.items()]
    used = [False] * len(rows)
    pivot_row: dict[int, int] = {}
    free = False
    for c in range(len(columns)):
        r = next((i for i, (coefficients, _) in enumerate(rows)
                  if not used[i] and coefficients.get(c, 0) != 0), None)
        if r is None:
            free = True
            continue
        lead = rows[r][0][c]
        rows[r][0] = {k: v / lead for k, v in rows[r][0].items()}
        rows[r][1] = rows[r][1] / lead
        used[r] = True
        pivot_row[c] = r
        pivot, pivot_value = rows[r]
        for i, (other, other_value) in enumerate(rows):
            factor = other.get(c)
            if i == r or not factor:
                continue
            for k, v in pivot.items():
                w = other.get(k, Fraction(0)) - factor * v
                if w == 0:
                    other.pop(k, None)
                else:
                    other[k] = w
            rows[i][1] = other_value - factor * pivot_value
    for i, (coefficients, value) in enumerate(rows):
        if not used[i] and (coefficients or value != 0):
            # an unused row has no coefficient left; its right side must vanish
            return INCONSISTENT, None
    if free:
        return NOT_UNIQUE, None
    solution = [rows[pivot_row[c]][1] for c in range(len(columns))]
    kind = UNIQUE_POSITIVE if all(value > 0 for value in solution) else UNIQUE_NOT_POSITIVE
    return kind, solution


def columns_of(system, rows: list[int], sides: list) -> list[dict]:
    """The support's columns of the alternative polyhedron, as farkas() writes them."""
    a = sparse.csr_matrix(system.a)
    columns = []
    for k in rows:
        column = {("var", int(a.indices[t])): Fraction(float(a.data[t]))
                  for t in range(a.indptr[k], a.indptr[k + 1])}
        column[("margin",)] = -Fraction(float(system.b[k]))
        columns.append(column)
    for j, side, _ in sides:
        low, high = system.bounds[j]
        if side == "lower":
            columns.append({("var", j): Fraction(-1), ("margin",): Fraction(float(low))})
        else:
            columns.append({("var", j): Fraction(1), ("margin",): -Fraction(float(high))})
    return columns


def outside(system, multipliers: dict, sides: list) -> tuple[int, Fraction]:
    """Bounds the exact check uses beyond the support, and the largest coefficient."""
    a = sparse.csr_matrix(system.a)
    coefficient: dict[int, Fraction] = {}
    for k, value in multipliers.items():
        y = Fraction(float(value))
        for t in range(a.indptr[k], a.indptr[k + 1]):
            j = int(a.indices[t])
            coefficient[j] = coefficient.get(j, Fraction(0)) + y * Fraction(float(a.data[t]))
    listed = {(j, side) for j, side, _ in sides}
    beyond = [abs(h) for j, h in coefficient.items()
              if h != 0 and (j, "lower" if h > 0 else "upper") not in listed]
    return len(beyond), max(beyond, default=Fraction(0))


def main() -> int:
    started = time.time()
    table = []
    failures = []
    tally: Counter = Counter()
    for label in RUNS:
        folder = repo_root() / "results" / "scan" / label
        paths = sorted(folder.glob("Q*.json"))
        records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        records = [r for r in records if r.get("farkas")]
        if not records:
            continue
        first = settings_of(records[0])
        network, _plant, mapping = build(first["filter_order"], first["cutoff"], first["margin"])
        for record in records:
            s = settings_of(record)
            limits = make_limits(network, gate_head_m=s["gate_head"], cap_scale=s["cap_scale"],
                                 band_tolerance_m=s["band"])
            scenario = scenario_for(record["fraction"], network, limits, overshoot=s["overshoot"],
                                    settle_margin=s["margin"], announced_block=s["announce"],
                                    outlet_headroom=s["headroom"],
                                    demand_scale=s["demand_scale"])
            programme = assemble(scenario, mapping)
            percent = round(100 * record["fraction"])
            stored = (record.get("certificate") or {}).get("digest")
            if stored and _digest(programme) != stored:
                failures.append(f"{label} {percent}%: the rebuilt programme's digest differs")
                continue
            names = list(programme.ratio.names)
            for claim, options, proof in proofs_of(record, names):
                where = f"{label} {percent}% {claim}"
                system = system_of(programme, **options)
                multipliers, sides = support_of(system, proof)
                valid, _margin = check(system, multipliers)
                if not valid or not proof.get("valid"):
                    failures.append(f"{where}: fails the exact check")
                rows = list(multipliers)
                kind, solution = restricted(columns_of(system, rows, sides),
                                            {("margin",): Fraction(1)})
                archived_vertex = bool(proof.get("exact_vertex"))
                if archived_vertex:
                    archived = [float(multipliers[k]) for k in rows] + \
                               [float(value) for _, _, value in sides]
                    if kind != UNIQUE_POSITIVE:
                        failures.append(f"{where}: archived as an exact vertex, but {kind}")
                    elif max(abs(float(value) - kept)
                             for value, kept in zip(solution, archived, strict=True)) > \
                            REPRODUCED * max(abs(kept) for kept in archived):
                        failures.append(f"{where}: the exact vertex differs from the archive")
                elif kind == UNIQUE_POSITIVE:
                    failures.append(f"{where}: an exact vertex the archive does not mark as one")
                count, largest = outside(system, multipliers, sides)
                tally[(archived_vertex, kind)] += 1
                table.append([
                    label, percent, claim, len(rows), len(sides),
                    "pass" if valid else "FAIL",
                    kind,
                    "yes" if kind == UNIQUE_POSITIVE else "no",
                    int(archived_vertex),
                    int(bool(proof.get("minimal"))),
                    count,
                    f"{float(largest):.3e}",
                ])
        print(f"{label}: {sum(1 for row in table if row[0] == label)} certificates "
              f"({time.time() - started:.0f} s)", flush=True)

    path = repo_root() / "results" / "tables" / "certificates_minimality.csv"
    write_csv(path, HEADER, table)

    vertices = [row for row in table if row[6] == UNIQUE_POSITIVE]
    others = [row for row in table if row[6] != UNIQUE_POSITIVE]
    print(f"\ncertificates: {len(table)}, pass the exact check: "
          f"{sum(row[5] == 'pass' for row in table)}")
    print(f"exact vertices (support irreducible by Theorem 2.4(c)): {len(vertices)}, by run: "
          + ", ".join(f"{run} {n}" for run, n in sorted(Counter(r[0] for r in vertices).items())))
    print(f"other certificates: {len(others)}; equations on the support: "
          + ", ".join(f"{kind} {n}" for kind, n in sorted(Counter(r[6] for r in others).items())))
    if others:
        counts = [row[10] for row in others]
        print(f"  bounds used beyond the support: {min(counts)}-{max(counts)}, largest "
              f"coefficient {max(float(row[11]) for row in others):.3e}")
    if vertices:
        counts = [row[10] for row in vertices]
        print(f"  (exact vertices, archived rounded vector: {min(counts)}-{max(counts)} bounds, "
              f"largest coefficient {max(float(row[11]) for row in vertices):.3e}; "
              "the exact vector uses none)")
    print(f"archived flag 'minimal' set on {sum(row[9] for row in table)} certificates; "
          f"support irreducible for {len(vertices)}")
    reference = [row for row in table if row[0] == RUNS[0]]
    print(f"reference run {RUNS[0]}: {len(reference)} certificates, "
          f"{sum(row[6] == UNIQUE_POSITIVE for row in reference)} exact vertices")
    print(f"wrote {path.relative_to(repo_root())} ({time.time() - started:.0f} s)")
    for failure in failures:
        print("FAIL", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

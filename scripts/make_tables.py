#!/usr/bin/env python3
"""Build the paper's tables from the result tables, and nothing else.

Every number is read from ``results/tables`` (and, for what a run changed,
from the settings its own scan records carry). Nothing is typed in, a point
with no verdict is printed as a dash rather than as a value, and the few
sentences of a caption that state a number take it from the same files.
Rerun after any scan and the tables follow the archive.

Four tables, each written twice - LaTeX for the manuscript and Markdown for
reading in a terminal:

``table1_scan``
    The scarcity scan on the reference run: the worst-off fraction of every
    alternative, the two relaxations beside them, and the verified bound on
    how far the proposed schedule is from the order-only one.
``table2_split``
    The worst-off user's shortfall split into the water balance, the filter
    and the block grid, and what the canal and the control law take - the
    four-part decomposition, with a check that the parts add up.
``table3_certificates``
    Every Farkas certificate of the reference run, grouped by what it proves.
``table4_sensitivity``
    The ten runs side by side, each reduced to what the paper says about it.

The LaTeX uses ``booktabs`` and ``array``, which the manuscript loads.

The tables are checked as they are built: the parts of the split must add
up to the shortfall, every certificate of the reference run must pass the
exact check again and none may be an exact vertex, as the caption of the
certificate table says (both are recomputed from the archive by
``scripts/check_minimality.py``, which must have been run first), the
order-only level must lie on its line wherever the line is claimed to hold,
and M1 must appear only where the caption of the scan table says it was
computed. A table that fails a check is not written.

    python scripts/make_tables.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lexshortfall.provenance import repo_root, write_text  # noqa: E402

REFERENCE = "main"
#: The runs in the order the sensitivity table lists them.
#: The fourth-order filter is not among them: with the source's design
#: procedure its closed loop is not stable (scripts/check_stability.py), so a
#: scan with it would describe the programme over its horizon, not a canal.
RUNS = (
    "main", "cut2e3", "kappa125", "kappa200",
    "head008", "head020", "budget", "band010", "band025",
    "cap090", "cap110",
)
#: How the caption of the sensitivity table counts the runs.
NUMBER_WORDS = {10: "ten", 11: "eleven", 12: "twelve"}
DASH = "---"           # no schedule, or no number: never a value
UNDECIDED = "n/d"      # the solver returned without deciding
#: A verified gap above this is reported as a gap. It is the saturation
#: tolerance of the staged procedure; the bounds themselves are far tighter.
GAP_SHOWN = 1.0e-6
#: How closely the parts of the split must add up to the shortfall.
ADDS_UP = 1.0e-8
#: Supply level at which the sensitivity table quotes the gap.
QUOTED = 40

CODES = ("B1", "B2", "B3", "B5", "B4")
#: A left-aligned paragraph column (needs the ``array`` package).
RAGGED = ">{\\raggedright\\arraybackslash}p"
FAMILY_TEX = {"C5'": "C5$'$", "C9'": "C9$'$"}

#: What a run changed, against the reference run's settings.
SETTING_TEX = {
    "filter_order": lambda v: f"filter order {v}",
    "cutoff_rad_per_s": lambda v: f"cut-off ${1e3 * v:g}\\cdot10^{{-3}}$ rad/s",
    "outlet_headroom": lambda v: f"$\\kappa={v:g}$",
    "gate_head_m": lambda v: f"$\\Delta H={v:g}$ m",
    "band_tolerance_m": lambda v: f"$\\varepsilon={v:g}$ m",
    "overshoot": lambda v: f"$\\gamma={v:g}$",
    "demand_scale": lambda v: f"demand $\\times{v:g}$",
    "cap_scale": lambda v: f"headroom $\\times{v:g}$",
    "announce_block": lambda v: f"announced in block {v}",
    "settle_margin_steps": lambda v: f"tail of {v} steps",
}


class TableError(SystemExit):
    """A table failed one of its own checks and was not written."""


# ---------------------------------------------------------------------------
# Reading the archive
# ---------------------------------------------------------------------------


def rows_of(label: str, kind: str) -> list[dict]:
    path = repo_root() / "results" / "tables" / f"{label}_{kind}.csv"
    if not path.exists():
        raise TableError(f"no such table: {path}. Run the scan (and the checks) first.")
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def value(text: str | None) -> float | None:
    return None if text in (None, "") else float(text)


def summary(label: str) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows_of(label, "summary"):
        out[row["code"]][int(row["percent"])] = row
    return out


def split(label: str) -> dict[int, dict]:
    return {int(row["percent"]): row for row in rows_of(label, "split")}


def ceiling(label: str) -> dict[int, dict]:
    return {int(row["percent"]): row for row in rows_of(label, "ceiling")}


def settings(label: str) -> dict:
    folder = repo_root() / "results" / "scan" / label
    records = sorted(folder.glob("Q*.json"))
    if not records:
        raise TableError(f"no scan records in {folder}")
    record = json.loads(records[0].read_text(encoding="utf-8"))
    return {key: record.get(key) for key in SETTING_TEX}


def worst_cell(entry: dict | None) -> str:
    if entry is None:
        return ""
    status = entry["status"]
    if status == "undecided":
        return UNDECIDED
    if status not in ("solved", "level only") or value(entry["worst"]) is None:
        return DASH
    return f"{float(entry['worst']):.4f}"


def tiny(number: float | None, places: int = 4) -> str:
    """A level-sized number in fixed point, a tiny one as a power of ten."""
    if number is None:
        return DASH
    if abs(number) >= 10.0 ** (-places):
        return f"{number:.{places}f}"
    if number == 0.0:
        return "0"
    mantissa, exponent = f"{number:.1e}".split("e")
    return f"${mantissa}\\cdot10^{{{int(exponent)}}}$"


def percents(numbers) -> str:
    """``95--35`` for a run of five-point steps, a list otherwise."""
    numbers = sorted(set(numbers), reverse=True)
    if len(numbers) > 2 and all(a - b == 5 for a, b in zip(numbers, numbers[1:])):
        return f"{numbers[0]}--{numbers[-1]}"
    return ", ".join(str(n) for n in numbers)


def family_tex(name: str) -> str:
    return FAMILY_TEX.get(name, name)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def plain(tex: str) -> str:
    """The Markdown reading of a LaTeX cell or caption."""
    text = re.sub(r"\$([0-9.]+)\\cdot10\^\{(-?[0-9]+)\}\$", r"\1e\2", tex)
    text = text.replace("\\%", "%").replace("---", "-").replace("--", "-")
    for old, new in (
        ("\\lambda", "lambda"), ("\\beta", "beta"), ("\\bar\\delta", "delta_bar"),
        ("\\omega", "omega"),
        ("\\kappa", "kappa"), ("\\Delta H", "dH"), ("\\varepsilon", "eps"),
        ("\\gamma", "gamma"), ("\\cdot", "*"), ("\\mathrm", ""), ("\\min_i", "min_i"),
        ("\\times", "x"), ("\\le", "<="), ("\\texttt", ""), ("\\,", " "),
    ):
        text = text.replace(old, new)
    return re.sub(r"[${}]", "", text)


def render(stem: str, caption: str, header: list[str], body: list[list[str]],
           columns: str, small: bool = True, sep: float = 4.0) -> list[Path]:
    tex = [
        "% Generated by scripts/make_tables.py - do not edit by hand.",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:{stem.split('_', 1)[1]}}}",
    ]
    if small:
        tex += ["\\footnotesize", f"\\setlength{{\\tabcolsep}}{{{sep:g}pt}}"]
    tex += [
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    tex += [" & ".join(row) + " \\\\" for row in body]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    md = [f"**{stem}.** {plain(caption)}", ""]
    md.append("| " + " | ".join(plain(cell) for cell in header) + " |")
    md.append("|" + "|".join("---" for _ in header) + "|")
    md += ["| " + " | ".join(plain(cell) for cell in row) + " |" for row in body]
    md.append("")

    out = repo_root() / "results" / "tables"
    return [
        write_text(out / f"{stem}.tex", "\n".join(tex)),
        write_text(out / f"{stem}.md", "\n".join(md)),
    ]


# ---------------------------------------------------------------------------
# Table 1: the scan
# ---------------------------------------------------------------------------


def table1() -> list[Path]:
    table, gaps = summary(REFERENCE), split(REFERENCE)
    levels = sorted({p for code in table for p in table[code]}, reverse=True)
    body = []
    for percent in levels:
        row = [str(percent)] + [worst_cell(table[code].get(percent)) for code in CODES]
        row.append(worst_cell(table["M0"].get(percent)))
        gap = gaps.get(percent)
        row.append(tiny(value(gap["proved_gap"])) if gap else DASH)
        row.append(worst_cell(table["M1"].get(percent)))
        body.append(row)
    # The caption says where M1 was computed; the archive is held to it.
    for percent in table["M1"]:
        gap = gaps.get(percent)
        bound = value(gap["proved_gap"]) if gap else None
        no_schedule = table["B4"].get(percent, {}).get("status") == "infeasible"
        if not no_schedule and (bound is None or bound <= GAP_SHOWN):
            raise TableError(
                f"{REFERENCE} {percent}%: M1 was computed where a schedule exists and "
                f"U - L does not exceed {GAP_SHOWN:g}, which the caption of table1_scan "
                f"rules out"
            )
    header = ["$s$ (\\%)", *CODES, "M0", "$U-L$", "M1"]
    caption = (
        "Worst-off delivered fraction $\\min_i r_i$ on the Corning Canal as a function of "
        "the allotted supply $s$, in per cent of the aggregate nominal draw. The columns "
        "B1--B5 give the schedule returned by each alternative (B4 to within "
        "$\\epsilon_{\\mathrm{sat}}=10^{-6}$ of its level); M0 and M1 are the first-stage "
        "levels of the schedule-only and free-gate relaxations, M1 being computed only where "
        "the verified bound $U-L$ on $\\lambda(\\mathrm{M0})-\\lambda(\\mathrm{B4})$ "
        "exceeds $10^{-6}$ or no schedule exists. A dash indicates that no schedule exists."
    )
    return render("table1_scan", caption, header, body, "r" * len(header))


# ---------------------------------------------------------------------------
# Table 2: where the shortfall comes from
# ---------------------------------------------------------------------------


def bracket(label: str, gaps: dict[int, dict]) -> float | None:
    """How far the converse bound L0 - U4 falls below U - L where the gap is shown.

    Read from ``<label>_bracket.csv``, which scripts/check_two_sided.py writes;
    ``None`` when that table has not been made, so the caption says nothing
    it cannot back. Every point where U - L exceeds GAP_SHOWN must have a
    verified, positive L0 - U4, and every point must have L0 - U4 <= U - L,
    or no caption is written at all.
    """
    path = repo_root() / "results" / "tables" / f"{label}_bracket.csv"
    if not path.exists():
        return None
    rows = {int(row["percent"]): row for row in rows_of(label, "bracket")}
    shortfall = []
    for percent, gap in gaps.items():
        high = float(gap["proved_gap"])
        row = rows.get(percent)
        if row is None:
            if high > GAP_SHOWN:
                raise TableError(f"{label} {percent}%: no converse bound where the gap is shown")
            continue
        if row["lower_M0_verified"] != "1" or row["upper_B4_finite"] != "1":
            raise TableError(f"{label} {percent}%: the converse bound is not verified")
        low = float(row["gap_low"])
        if abs(float(row["gap_high"]) - high) > 0.0:
            raise TableError(f"{label} {percent}%: the bracket table quotes another U - L")
        if low > high:
            raise TableError(f"{label} {percent}%: L0 - U4 exceeds U - L")
        if high > GAP_SHOWN:
            if low <= 0.0:
                raise TableError(f"{label} {percent}%: the gap is not proved positive")
            shortfall.append(high - low)
    return max(shortfall) if shortfall else None


def table2() -> list[Path]:
    table, gaps, line = summary(REFERENCE), split(REFERENCE), ceiling(REFERENCE)
    body, canal = [], []
    slope = balance = None
    for percent in sorted(gaps, reverse=True):
        gap, point = gaps[percent], line[percent]
        if point["exact"] != "True" or point["agrees"] != "True":
            raise TableError(f"{REFERENCE} {percent}%: M0 is not on its line; no split")
        beta, water = float(point["beta"]), float(point["water_balance"])
        slope, balance = beta, water
        lower, upper = float(gap["lower_B4"]), float(gap["upper_M0"])
        drop = 1.0 - percent / 100.0
        parts = (drop * water, drop * (beta - water), upper - lower)
        if abs(sum(parts) - (1.0 - lower)) > ADDS_UP:
            raise TableError(f"{REFERENCE} {percent}%: the parts do not add up to 1 - L")
        free = table["M1"].get(percent)
        if free is not None and free["status"] == "level only":
            level = float(free["worst"])
            canal.append(abs(upper - level))
            law = tiny(level - lower)
        else:
            law = DASH
        body.append([str(percent), f"{1.0 - lower:.4f}", f"{parts[0]:.4f}",
                     f"{parts[1]:.4f}", tiny(parts[2]), law])
    header = ["$s$ (\\%)", "$1-L$", "Water balance", "Filter, block grid",
              "Canal and control law: $U-L$", "Control law: $\\lambda(\\mathrm{M1})-L$"]
    largest = max(canal) if canal else None
    caption = (
        "Decomposition of the worst-off user's shortfall on the Corning Canal. "
        "$1-L$ is the shortfall of B4 at its verified level and, before rounding, equals the "
        f"sum of the next three columns to within {tiny(ADDS_UP)}. The first two columns "
        "follow from the four-part decomposition and sum "
        f"to $\\beta(1-s)$, "
        f"$\\beta={slope:.7f}$, and give the water balance $(1-s)\\,\\omega$, "
        f"$\\omega={balance:.7f}$, and the contribution of the filter and the block grid; "
        "$U-L$ bounds the joint contribution of the canal and the control law."
    )
    converse = bracket(REFERENCE, gaps)
    if converse is not None:
        caption += (
            f" Where $U-L$ exceeds {tiny(GAP_SHOWN)}, the verified lower bound $L_0-U_4$ on "
            f"the same contribution is positive and smaller than $U-L$ by at most "
            f"{tiny(converse)}."
        )
    if largest is not None:
        agreement = (
            "agrees with the schedule-only level in every digit kept in the summary files"
            if largest == 0.0
            else f"differs from the schedule-only level by at most {tiny(largest, 9)}"
        )
        caption += (
            f" Where the free-gate level was computed, it {agreement}; the contribution of "
            "the canal is therefore zero at these points to the accuracy of the solver, and "
            "the last column gives the contribution of the control law."
        )
    right = ">{\\raggedleft\\arraybackslash}p{2.7cm}"
    return render("table2_split", caption, header, body, "rrrr" + right + right)


# ---------------------------------------------------------------------------
# Table 3: the certificates
# ---------------------------------------------------------------------------


def statement(claim: str) -> tuple[str, str, str | None]:
    """(kind, sort key, user) of a recorded claim; the order-only twin aside."""
    if claim.startswith("never_filled:"):
        _, user, _ = claim.split(":")
        number = re.search(r"(\d+)", user)
        return "never", user, number.group(1) if number else user
    if claim.startswith("no_schedule"):
        return "none", "", None
    return "all", "", None


def table3() -> list[Path]:
    rows = rows_of(REFERENCE, "farkas")
    twin = {(row["percent"], row["claim"]): row for row in rows}
    # The archived flag "minimal" is not used: it holds only for exact vertices
    # (scripts/check_minimality.py). What the caption says is checked against
    # that script's table instead.
    status = {
        (row["percent"], row["claim"]): row
        for row in rows_of("certificates", "minimality")
        if row["run"] == REFERENCE
    }
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        claim = row["claim"]
        if row["found"] != "1":
            continue
        where = f"{REFERENCE} {row['percent']}% {claim}"
        checked = status.get((row["percent"], claim))
        if checked is None or checked["exact_check"] != "pass":
            raise TableError(f"{where}: not recomputed, or fails the exact check")
        if claim.endswith("order_only"):
            continue
        if checked["support_irreducible"] != "no":
            raise TableError(f"{where}: an exact vertex, but the caption says there is none")
        kind, _, user = statement(claim)
        key = (kind, user, row["indispensable"])
        groups[key].append(row)

    def counts(row: dict) -> dict[str, int]:
        out = {}
        for item in row["families"].split():
            name, number = item.rsplit(":", 1)
            out[name] = int(number)
        return out

    def order_only(row: dict) -> str:
        claim = row["claim"]
        if claim.endswith(":full"):
            other = claim[: -len(":full")] + ":order_only"
        else:
            other = claim + "_order_only"
        found = twin.get((row["percent"], other))
        return DASH if found is None else ("yes" if found["found"] == "1" else "no")

    order = {"all": 0, "never": 1, "none": 2}
    body = []
    for (kind, user, essential), members in sorted(
        groups.items(), key=lambda item: (order[item[0][0]], int(item[0][1] or 0), item[0][2])
    ):
        title = {
            "all": "Not every request can be filled",
            "never": f"User {user}'s request can never be filled",
            "none": "No schedule exists",
        }[kind]
        sizes = [int(m["size"]) for m in members]
        families: dict[str, list[int]] = defaultdict(list)
        bounds = []
        for member in members:
            found = counts(member)
            for name, number in found.items():
                families[name].append(number)
            bounds.append(int(member["size"]) - sum(found.values()))

        def span(numbers: list[int]) -> str:
            lo, hi = min(numbers), max(numbers)
            return str(lo) if lo == hi else f"{lo}--{hi}"

        listed = [f"{family_tex(name)} {span(numbers)}" for name, numbers in
                  sorted(families.items(), key=lambda item: (item[0] == "request", item[0]))]
        if any(bounds):
            listed.append(f"bounds {span(bounds)}")
        twins = {order_only(m) for m in members}
        body.append([
            title,
            percents(int(m["percent"]) for m in members),
            span(sizes),
            ", ".join(listed),
            ", ".join(family_tex(name) for name in essential.split()),
            twins.pop() if len(twins) == 1 else "partly",
        ])
    header = ["Statement", "$s$ (\\%)", "Rows", "Support by family",
              "Indispensable", "Also in M0"]
    caption = (
        "Farkas certificates of the reference run. Every certificate passes the check in "
        "exact rational arithmetic; none is an exact vertex, so none is claimed to be "
        "minimal. The column ``Rows'' gives the number of rows and variable bounds (C1, C4) "
        "in its support. A family is indispensable when the same system without it is "
        "proved feasible. The column ``Also in M0'' indicates whether the statement also "
        "has a certificate in the schedule-only system."
    )
    return render("table3_certificates", caption, header, body,
                  f"{RAGGED}{{3.1cm}}rr{RAGGED}{{4.9cm}}{RAGGED}{{2.0cm}}l")


# ---------------------------------------------------------------------------
# Table 4: the ten runs
# ---------------------------------------------------------------------------


def change(label: str, reference: dict) -> str:
    if label == REFERENCE:
        return "reference"
    mine = settings(label)
    moved = [SETTING_TEX[key](mine[key]) for key in SETTING_TEX
             if mine.get(key) != reference.get(key)]
    return ", ".join(moved) if moved else "none"


def no_schedule(label: str) -> str:
    found: dict[int, set[str]] = {}
    for row in rows_of(label, "farkas"):
        if row["claim"] == "no_schedule" and row["found"] == "1":
            found[int(row["percent"])] = set(row["indispensable"].split())
    if not found:
        return DASH
    common = set.intersection(*found.values())
    text = ", ".join(family_tex(name) for name in sorted(common))
    extra = defaultdict(list)
    for percent, names in found.items():
        for name in names - common:
            extra[name].append(percent)
    for name, where in sorted(extra.items()):
        text += f" (+{family_tex(name)} at {percents(where)})"
    return text


def table4() -> list[Path]:
    reference = settings(REFERENCE)
    body, agreement = [], 0.0
    for label in RUNS:
        table, gaps, line = summary(label), split(label), ceiling(label)
        first = line[max(line)]
        for point in line.values():
            if point["agrees"] != "True":
                raise TableError(f"{label} {point['percent']}%: M0 is off its line")
            agreement = max(agreement, abs(float(point["difference"])))
        onset = [p for p, row in gaps.items() if float(row["proved_gap"]) > GAP_SHOWN]
        quoted = gaps.get(QUOTED)
        b4 = table["B4"]
        lowest = [p for p, row in b4.items() if row["status"] == "solved"]
        undecided = sorted(
            (code, p) for code in table for p, row in table[code].items()
            if row["status"] == "undecided"
        )
        if undecided:
            by_code = defaultdict(list)
            for code, percent in undecided:
                by_code[code].append(percent)
            # alternatives undecided at the same points share one entry
            by_points = defaultdict(list)
            for code, where in by_code.items():
                by_points[tuple(where)].append(code)
            pending = "; ".join(
                f"{', '.join(codes)} at {percents(list(where))}"
                for where, codes in by_points.items()
            )
        else:
            pending = "none"
        body.append([
            f"\\texttt{{{label}}}",
            change(label, reference),
            f"{float(first['beta']):.4f}",
            f"{float(first['exact_from']):.3f}",
            str(max(onset)) if onset else "none",
            tiny(value(quoted["proved_gap"])) if quoted else DASH,
            str(min(lowest)) if lowest else DASH,
            no_schedule(label),
            pending,
        ])
    header = ["Run", "Change", "$\\beta$", "$1-\\bar\\delta$", "Gap from",
              f"$U-L$ at {QUOTED}\\%", "Down to", "No schedule: indispensable",
              "Not decided"]
    caption = (
        f"Summary of the {NUMBER_WORDS.get(len(RUNS), str(len(RUNS)))} runs. "
        "$\\beta$ and $1-\\bar\\delta$ denote the slope of the "
        "source-limited line and the lowest supply at which the line is exact; in every run, "
        f"each archived M0 level lies on its line to within {tiny(agreement, 9)}. "
        "``Gap from'' is the highest supply, in per cent, at which the verified gap $U-L$ "
        "exceeds $10^{-6}$; ``Down to'' is the lowest supply at which a schedule exists."
    )
    if any(row[-1] != "none" for row in body):
        caption += (
            " ``Not decided'' lists the cells for which no verdict was obtained; these cells "
            "are not counted as infeasible."
        )
        columns = f"l{RAGGED}{{2.0cm}}rrrrr{RAGGED}{{2.2cm}}{RAGGED}{{1.8cm}}"
    else:
        # every cell decided: the column would only repeat "none", and its
        # width goes to the two columns that would otherwise wrap
        header = header[:-1]
        body = [row[:-1] for row in body]
        columns = f"l{RAGGED}{{3.1cm}}rrrrr{RAGGED}{{3.1cm}}"
    return render("table4_sensitivity", caption, header, body, columns, sep=3.0)


def census() -> str:
    """Every Farkas certificate of every run in the table, counted.

    The article quotes these totals - how many certificates the runs
    produced, that every one passes the exact check, and how many are exact
    vertices, the only ones whose supports it calls minimal - so they are
    counted here from the records rather than typed, and compared with what
    ``scripts/check_minimality.py`` recomputed. A certificate that fails the
    exact check stops the tables, because the article says none does. The
    archived flag ``minimal`` is not counted: it holds only for exact
    vertices.
    """
    found = valid = exact = 0
    for label in RUNS:
        folder = repo_root() / "results" / "scan" / label
        for path in sorted(folder.glob("Q*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            proofs = []
            for claim, entry in (record.get("farkas") or {}).items():
                if claim == "never_filled":
                    for user, kinds in entry.items():
                        for kind, proof in kinds.items():
                            proofs.append((f"{claim} {user} {kind}", proof))
                else:
                    proofs.append((claim, entry))
            for claim, proof in proofs:
                if not isinstance(proof, dict) or not proof.get("found"):
                    continue
                found += 1
                if not proof.get("valid"):
                    raise TableError(f"{label} {path.stem}: {claim} fails the exact check")
                valid += 1
                exact += bool(proof.get("exact_vertex"))
    recomputed = [row for row in rows_of("certificates", "minimality") if row["run"] in RUNS]
    irreducible = sum(row["support_irreducible"] == "yes" for row in recomputed)
    passed = sum(row["exact_check"] == "pass" for row in recomputed)
    if len(recomputed) != found or passed != valid or irreducible != exact:
        raise TableError(
            f"the archive has {found} certificates, {valid} valid, {exact} exact vertices; "
            f"scripts/check_minimality.py found {len(recomputed)}, {passed} and {irreducible}"
        )
    return (
        f"certificates in the {len(RUNS)} runs: {found} found, {valid} pass the exact check, "
        f"{exact} exact vertices (supports irreducible), {found - exact} other"
    )


def main() -> int:
    written = []
    for build in (table1, table2, table3, table4):
        written += build()
    for path in written:
        print(path.relative_to(repo_root()))
    print(census())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

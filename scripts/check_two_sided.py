#!/usr/bin/env python3
"""Bound the gap lambda(M0) - lambda(B4) from below as well as from above.

Every scan point carries two bounds that hold whatever the solver did
(lexshortfall.verify): U >= lambda(M0), from the dual of M0's first stage,
and L <= lambda(B4), from a schedule checked row by row in exact
arithmetic. So U - L bounds the gap from above, and where U - L is tiny
the canal and the control law provably cost the worst-off user nothing.

Where the gap is positive, U - L cannot show it: an upper bound on a gap
says nothing about whether the gap is there. This script adds the two
bounds the other way round, with the same two functions and nothing new:

    L0 <= lambda(M0)   a schedule of M0's slightly tightened first stage,
                       checked in exact arithmetic against M0's rows;
    U4 >= lambda(B4)   the Neumaier-Shcherbina bound on B4's first stage,
                       evaluated in exact arithmetic from the solver's duals;

so that  L0 - U4 <= lambda(M0) - lambda(B4) <= U - L.  A positive L0 - U4
proves that the canal and the control law together lower the worst-off
level by at least that much.

Each programme is rebuilt from the settings its own record carries,
through the same functions the scan and scripts/check_digests.py use, and
its digest is compared with the stored one before any bound is computed;
a point whose instance cannot be reproduced is reported and skipped.

Writes results/tables/<label>_bracket.csv for each label given.

    python scripts/check_two_sided.py                # the reference run
    python scripts/check_two_sided.py main --only 0.5 0.35
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.certificate import _digest  # noqa: E402
from lexshortfall.leximin import LeximinError  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from lexshortfall.upperbound import order_only_programme  # noqa: E402
from lexshortfall.verify import (  # noqa: E402
    VerifyError,
    safe_upper_level,
    verified_first_stage,
)
from check_digests import settings_of  # noqa: E402
from run_experiments import build, make_limits, scenario_for, write_csv  # noqa: E402

HEADER = [
    "percent",
    "lower_M0",
    "lower_M0_verified",
    "upper_B4",
    "upper_B4_finite",
    "gap_low",
    "gap_high",
    "seconds",
]


def programme_of(record: dict, cache: dict):
    """The record's instance, rebuilt from the settings the record carries."""
    s = settings_of(record)
    key = (s["filter_order"], s["cutoff"], s["margin"])
    if key not in cache:
        cache[key] = build(s["filter_order"], s["cutoff"], s["margin"])
    network, _plant, mapping = cache[key]
    limits = make_limits(
        network,
        gate_head_m=s["gate_head"],
        cap_scale=s["cap_scale"],
        band_tolerance_m=s["band"],
    )
    scenario = scenario_for(
        record["fraction"],
        network,
        limits,
        overshoot=s["overshoot"],
        settle_margin=s["margin"],
        announced_block=s["announce"],
        outlet_headroom=s["headroom"],
        demand_scale=s["demand_scale"],
    )
    return assemble(scenario, mapping)


def bracket(label: str, only: "list[float] | None", cache: dict) -> int:
    folder = repo_root() / "results" / "scan" / label
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("Q*.json"))
    ]
    if not records:
        print(f"{label}: no records in {folder}")
        return 1

    rows, status = [], 0
    print(f"\n{label}: L0 <= lambda(M0), U4 >= lambda(B4), both exact")
    print(f"  {'s':>4}  {'L0':>12}  {'U4':>12}  {'L0 - U4':>11}  {'U - L':>11}  {'s':>6}")
    for record in sorted(records, key=lambda item: -item["fraction"]):
        fraction = float(record["fraction"])
        if only and not any(abs(fraction - f) < 1e-9 for f in only):
            continue
        split = record.get("shortfall_split")
        if not split or split.get("proved_gap") is None:
            continue  # no schedule at this point, or no upper half to pair with
        percent = round(100 * fraction)
        programme = programme_of(record, cache)
        stored = (record.get("certificate") or {}).get("digest")
        if not stored or _digest(programme) != stored:
            print(f"  {percent:>3}%  instance does not match its record; skipped")
            status = 1
            continue
        clock = time.perf_counter()
        try:
            low = verified_first_stage(order_only_programme(programme))
            up = safe_upper_level(programme.ratio)
        except (LeximinError, VerifyError) as trouble:
            print(f"  {percent:>3}%  not bounded: {trouble}")
            status = 1
            continue
        seconds = time.perf_counter() - clock
        proved = bool(low["feasible"]) and bool(up["finite"])
        gap_low = low["level"] - up["bound"] if proved else None
        rows.append(
            [
                percent,
                low["level"],
                1 if low["feasible"] else 0,
                up["bound"],
                1 if up["finite"] else 0,
                gap_low,
                split["proved_gap"],
                round(seconds, 3),
            ]
        )
        shown = f"{gap_low:11.3e}" if gap_low is not None else "   not proved"
        print(
            f"  {percent:>3}%  {low['level']:12.9f}  {up['bound']:12.9f}  {shown}  "
            f"{split['proved_gap']:11.3e}  {seconds:6.1f}",
            flush=True,
        )

    if rows and not only:
        target = repo_root() / "results" / "tables" / f"{label}_bracket.csv"
        write_csv(target, HEADER, rows)
        print(f"  table  {target.relative_to(repo_root()).as_posix()}")
    return status


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", nargs="*", default=["main"])
    parser.add_argument(
        "--only", nargs="+", type=float, metavar="F",
        help="bound only these fractions and write no table, e.g. --only 0.5",
    )
    args = parser.parse_args(argv)
    cache: dict = {}
    status = 0
    for label in args.labels:
        status |= bracket(label, args.only, cache)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

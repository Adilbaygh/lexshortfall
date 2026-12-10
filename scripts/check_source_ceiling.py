#!/usr/bin/env python3
"""Is every archived M0 level on the line its filter predicts?

The schedule-only bound M0 is a straight line in the supply level,
``lambda(M0) = 1 - beta (1 - s)``, wherever the supply is at least
``1 - depth``, and it lies on or below that line everywhere
(:mod:`lexshortfall.ceiling`). ``beta`` and ``depth`` come from two small
programmes that see the filter, the restriction's shape, the window and
the announcement, and nothing of the canal or of the supply level - so the
line can be computed once per filter and then held against every point the
scan solved.

This rebuilds each label's scenario from the settings its own records
carry, through the same ``scenario_for`` the scan uses, computes the line,
and compares it with M0's first-stage level at every archived point. A
point agrees when, inside the line's range, the two differ by no more than
M0's declared accuracy and, outside it, M0 is not above the line by more
than that. The largest difference actually found is printed, because the
declared accuracy is far coarser than the agreement and a reader should
see both.

One table per label is written beside the scan's own,
``results/tables/<label>_ceiling.csv``, and with it the slope programme's
solution step by step, ``results/tables/<label>_ceiling_profile.csv``: the
share of the cut in force, the optimal block reduction and that reduction
as the filter delivers it, all in units of the depth times the nominal draw
(:func:`lexshortfall.ceiling.reduction_profile`). The exit status is 1 if any
point disagrees or any label cannot be checked.

    python scripts/check_source_ceiling.py              # every label
    python scripts/check_source_ceiling.py main cut2e3  # some of them
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.ceiling import CeilingError, reduction_profile, source_ceiling  # noqa: E402
from lexshortfall.config import (  # noqa: E402
    ANNOUNCE_BLOCKS,
    BAND_TOLERANCE_M,
    BLOCKS,
    DT_PLANT_S,
    GATE_HEAD_M,
    OUTLET_HEADROOM,
    SETTLE_MARGIN_STEPS,
    STEPS_PER_BLOCK,
)
from lexshortfall.delivery import FilterSpec, delivery_operator  # noqa: E402
from lexshortfall.network import corning_cascade  # noqa: E402
from lexshortfall.plant import horizon_for  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from run_experiments import make_limits, scenario_for, write_csv  # noqa: E402

#: Used only when a record does not declare M0's accuracy itself.
DEFAULT_ACCURACY = 1.0e-6

HEADER = [
    "percent",
    "supply",
    "beta",
    "depth",
    "exact_from",
    "water_balance",
    "line",
    "m0_level",
    "difference",
    "accuracy",
    "exact",
    "agrees",
]


PROFILE_HEADER = ["step", "minute", "share", "held", "delivered"]


def settings_of(record: dict) -> dict:
    """What this record says it was solved on, with the frozen defaults."""
    return {
        "filter_order": record.get("filter_order", 3),
        "cutoff": record.get("cutoff_rad_per_s", 3.0e-3),
        "margin": record.get("settle_margin_steps", SETTLE_MARGIN_STEPS),
        "gate_head": record.get("gate_head_m", GATE_HEAD_M),
        "cap_scale": record.get("cap_scale", 1.0),
        "band": record.get("band_tolerance_m", BAND_TOLERANCE_M),
        "announce": record.get("announce_block", ANNOUNCE_BLOCKS),
        "headroom": record.get("outlet_headroom", OUTLET_HEADROOM),
        "demand_scale": record.get("demand_scale", 1.0),
        "overshoot": record.get("overshoot", 0.0),
    }


def m0_level(record: dict) -> tuple[float | None, float]:
    """M0's first-stage level at this point and the accuracy it declares."""
    entry = record.get("variants", {}).get("M0")
    if not entry or entry.get("status") != "solved":
        return None, DEFAULT_ACCURACY
    detail = entry.get("detail") or {}
    levels = detail.get("stage_levels") or []
    level = float(levels[0]) if levels else float(entry["worst"])
    return level, float(detail.get("accuracy_bound", DEFAULT_ACCURACY))


def check(label: str) -> tuple[bool, str]:
    folder = repo_root() / "results" / "scan" / label
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("Q*.json"))
    ]
    if not records:
        return False, f"{label}: no scan points in {folder.name}"
    settings = {json.dumps(settings_of(record), sort_keys=True) for record in records}
    if len(settings) != 1:
        return False, f"{label}: the points were not all solved on the same settings"
    chosen = settings_of(records[0])

    network = corning_cascade()
    limits = make_limits(
        network,
        gate_head_m=chosen["gate_head"],
        cap_scale=chosen["cap_scale"],
        band_tolerance_m=chosen["band"],
    )
    scenario = scenario_for(
        float(records[0]["fraction"]),
        network,
        limits,
        overshoot=chosen["overshoot"],
        settle_margin=chosen["margin"],
        announced_block=chosen["announce"],
        outlet_headroom=chosen["headroom"],
        demand_scale=chosen["demand_scale"],
    )
    spec = FilterSpec(
        order=chosen["filter_order"],
        cutoff_rad_per_s=chosen["cutoff"],
        sample_time_s=DT_PLANT_S,
    )
    gamma = delivery_operator(
        spec, horizon_for(BLOCKS, margin=chosen["margin"]), BLOCKS, STEPS_PER_BLOCK
    )
    try:
        ceiling = source_ceiling(scenario, gamma)
    except CeilingError as error:
        return False, f"{label}: outside the ceiling's conditions - {error}"

    rows, worst_inside, disagreements, inside_count = [], 0.0, 0, 0
    for record in sorted(records, key=lambda item: -float(item["fraction"])):
        supply = float(record["fraction"])
        level, accuracy = m0_level(record)
        line = ceiling.level(supply)
        exact = ceiling.holds(supply)
        if level is None:
            difference, agrees = None, None
            disagreements += 1
        else:
            difference = level - line
            if exact:
                inside_count += 1
                worst_inside = max(worst_inside, abs(difference))
                agrees = abs(difference) <= accuracy
            else:
                agrees = difference <= accuracy
            disagreements += 0 if agrees else 1
        rows.append(
            [
                round(100 * supply),
                supply,
                ceiling.beta,
                ceiling.depth,
                ceiling.exact_from,
                ceiling.water_balance,
                line,
                level,
                difference,
                accuracy,
                exact,
                agrees,
            ]
        )
    write_csv(repo_root() / "results" / "tables" / f"{label}_ceiling.csv", HEADER, rows)
    profile = reduction_profile(scenario, gamma, ceiling)
    minutes = DT_PLANT_S / 60.0
    write_csv(
        repo_root() / "results" / "tables" / f"{label}_ceiling_profile.csv",
        PROFILE_HEADER,
        [[step, step * minutes, *map(float, row)] for step, row in enumerate(profile)],
    )
    water = "-" if ceiling.water_balance is None else f"{ceiling.water_balance:.7f}"
    summary = (
        f"{label:9s} beta {ceiling.beta:.7f}  water balance {water}  "
        f"exact for s >= {ceiling.exact_from:.4f}  points {len(rows)} "
        f"(inside {inside_count})  largest |M0 - line| inside {worst_inside:.1e}  "
        f"{'all agree' if disagreements == 0 else f'{disagreements} DISAGREE'}"
    )
    return disagreements == 0, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", nargs="*", help="scan labels; default every one")
    args = parser.parse_args(argv)
    scan = repo_root() / "results" / "scan"
    labels = args.labels or sorted(path.name for path in scan.iterdir() if path.is_dir())
    good = True
    for label in labels:
        ok, line = check(label)
        print(line, flush=True)
        good = good and ok
    print("every point agrees with its line" if good else "NOT every point agrees")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())

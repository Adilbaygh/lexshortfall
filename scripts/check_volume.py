#!/usr/bin/env python3
"""How much water counts as service under each alternative, against its ceiling.

The utilitarian alternative B3 maximises the plain sum of the capped
fractions, and that sum weighs a small request like a large one. Weighted
by the requests, the sum is the volume delivered inside the windows and
counted as service, sum_i D_i r_i(z). Theorem 2.3(a) of the article bounds
it for every admissible schedule:

    sum_i D_i r_i(z) <= (1 - beta (1 - s)) sum_i D_i,

because its proof averages the users' deficits with weights proportional
to the requests (D_i = qbar_i T_w dt) before it takes the largest one.

This script reads the archived fractions of a run, rebuilds each request
from the settings its record carries (scenario_for, the scan's own
definition; no programme is solved), takes beta from the run's ceiling
table, and reports how far each alternative falls below the ceiling.
A volume above the ceiling by more than the archive's rounding would
contradict the theorem, and is reported as a failure.

Writes results/tables/<label>_volume.csv: one row per supply level and
alternative.

    python scripts/check_volume.py                 # the reference run
    python scripts/check_volume.py main kappa125
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.network import corning_cascade  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from check_digests import settings_of  # noqa: E402
from run_experiments import make_limits, scenario_for, write_csv  # noqa: E402

CODES = ("B1", "B2", "B3", "B4", "B5")
HEADER = ["percent", "code", "volume_m3", "ceiling_m3", "below_ceiling_m3", "below_ceiling_rel"]

#: Allowed excess over the ceiling, relative: the fractions are archived
#: to double precision and beta to ten digits in the ceiling table.
TOLERANCE = 1.0e-8


def beta_of(label: str) -> float:
    path = repo_root() / "results" / "tables" / f"{label}_ceiling.csv"
    with path.open(encoding="utf-8") as handle:
        values = {float(row["beta"]) for row in csv.DictReader(handle)}
    if len(values) != 1:
        raise SystemExit(f"{path.name}: expected one slope, found {sorted(values)}")
    return values.pop()


def requests_of(record: dict, network) -> dict:
    s = settings_of(record)
    limits = make_limits(
        network, gate_head_m=s["gate_head"], cap_scale=s["cap_scale"],
        band_tolerance_m=s["band"],
    )
    scenario = scenario_for(
        record["fraction"], network, limits, overshoot=s["overshoot"],
        settle_margin=s["margin"], announced_block=s["announce"],
        outlet_headroom=s["headroom"], demand_scale=s["demand_scale"],
    )
    return {user.name: float(user.demand_m3) for user in scenario.users}


def check(label: str, network) -> int:
    folder = repo_root() / "results" / "scan" / label
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("Q*.json"))]
    if not records:
        print(f"{label}: no records in {folder}")
        return 1
    beta = beta_of(label)
    rows, failures = [], 0
    print(f"\n{label}: volume counted as service, sum_i D_i r_i, against "
          f"(1 - beta (1 - s)) sum_i D_i with beta = {beta:.10f}")
    print(f"  {'s':>4}  {'ceiling m3':>12}  " + "  ".join(f"{c:>10}" for c in CODES))
    for record in sorted(records, key=lambda item: -item["fraction"]):
        fraction = float(record["fraction"])
        percent = round(100 * fraction)
        demand = requests_of(record, network)
        total = sum(demand.values())
        ceiling = (1.0 - beta * (1.0 - fraction)) * total
        cells = []
        for code in CODES:
            entry = record.get("variants", {}).get(code)
            if not entry or entry.get("status") != "solved":
                cells.append(f"{'-':>10}")
                continue
            volume = sum(demand[name] * float(r) for name, r in entry["ratios"].items())
            below = ceiling - volume
            if below < -TOLERANCE * total:
                failures += 1
            rows.append([percent, code, volume, ceiling, below, below / ceiling])
            cells.append(f"{-below:>10.3f}")
        print(f"  {percent:>3}%  {ceiling:>12.3f}  " + "  ".join(cells))
    out = repo_root() / "results" / "tables" / f"{label}_volume.csv"
    write_csv(out, HEADER, rows)
    print(f"  (volume minus ceiling, m3) wrote {out.relative_to(repo_root())}")
    if failures:
        print(f"  FAIL: {failures} volumes above the ceiling")
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    labels = argv or ["main"]
    network = corning_cascade()
    status = 0
    for label in labels:
        status |= check(label, network)
    print("\nOK: no volume exceeds its ceiling" if status == 0 else "\nFAIL")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

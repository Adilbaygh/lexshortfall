#!/usr/bin/env python3
"""Do the leximin schedules keep the levels inside their band in the warm-up?

C7 bounds the pool levels only from the step ``limits.warm_up_steps`` on:
C11 leaves the first steps free while the feed-forward settles. That gap
is a modelling choice, so the levels the schedules produce in those steps
are checked here rather than assumed harmless.

Every archived point with a schedule is rebuilt from the settings its
record carries, through the same functions the scan uses; its digest is
compared with the stored one, its leximin is solved again, and the ratios
must agree with the archive. The levels of the returned schedule on the
steps 1 .. warm_up_steps - 1 are then evaluated through the programme's own
response map, the map whose rows the programme imposes from the warm-up on
(scripts/check_tail.py shows that a closed-loop simulation reproduces it).
The smallest distance of these levels to the band of C7 is reported, and
the same distance from the warm-up on for comparison; a negative value
would mean a level outside its band.

Writes results/tables/<label>_warmup.csv for each label given; exit
status 1 if a level leaves its band in the warm-up or a ratio differs from
the archive.

    python scripts/check_warm_up.py                 # all eleven runs
    python scripts/check_warm_up.py main cut2e3
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.baselines import leximin  # noqa: E402
from lexshortfall.certificate import _digest  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from check_digests import settings_of  # noqa: E402
from run_experiments import build, make_limits, scenario_for, write_csv  # noqa: E402

RUNS = ("main", "cut2e3", "kappa125", "kappa200", "head008", "head020",
        "budget", "band010", "band025", "cap090", "cap110")
REPRODUCED = 1.0e-9     # agreement of the ratios with the archive

HEADER = [
    "percent",
    "worst_B4",
    "ratio_mismatch",
    "warm_up_steps",
    "margin_C7_warm_up_m",
    "pool_index_of_margin",
    "largest_deviation_warm_up_m",
    "margin_C7_after_m",
]


def band_margin(levels: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Distance of every level to the nearer edge of its pool's band."""
    return np.minimum(levels - band[:, 0], band[:, 1] - levels)


def check_point(record: dict, network, mapping) -> list:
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
    programme = assemble(scenario, mapping)
    stored = (record.get("certificate") or {}).get("digest")
    if stored and _digest(programme) != stored:
        raise SystemExit(
            f"{record['label']} {record['fraction']:.0%}: the rebuilt instance "
            "does not match the archive"
        )

    result = leximin(programme)
    archived = record["variants"]["B4"]["ratios"]
    mismatch = max(
        abs(float(value) - float(archived[name]))
        for name, value in zip(programme.ratio.names, result.ratios)
    )

    levels = np.asarray(programme.levels_at(result.z))
    band = np.array(limits.level_band_m)
    warm = limits.warm_up_steps
    early = band_margin(levels[1:warm], band)
    after = band_margin(levels[warm:], band)
    _step, pool = np.unravel_index(int(np.argmin(early)), early.shape)
    return [
        round(record["fraction"] * 100),
        float(min(result.ratios)),
        mismatch,
        warm,
        float(early.min()),
        int(pool),
        float(np.abs(levels[1:warm]).max()),
        float(after.min()),
    ]


def run(label: str) -> bool:
    folder = repo_root() / "results" / "scan" / label
    records = []
    for path in sorted(folder.glob("Q*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("variants", {}).get("B4", {}).get("feasible"):
            records.append(record)
    if not records:
        raise SystemExit(f"{label}: no archived point has a schedule")
    s = settings_of(records[0])
    network, _plant, mapping = build(s["filter_order"], s["cutoff"], s["margin"])
    print(f"{label}: {len(records)} points with a schedule")
    rows = []
    for record in sorted(records, key=lambda r: -r["fraction"]):
        started = time.time()
        row = check_point(record, network, mapping)
        rows.append(row)
        print(
            f"  {row[0]:3d}%  B4 {row[1]:.10f} (archive {row[2]:.1e}); steps 1-{row[3] - 1}: "
            f"margin to the band {row[4]:.4f} m (pool index {row[5]}), largest deviation "
            f"{row[6]:.4f} m; from step {row[3]}: margin {row[7]:.4f} m  "
            f"({time.time() - started:.0f} s)"
        )
    out = repo_root() / "results" / "tables" / f"{label}_warmup.csv"
    write_csv(out, HEADER, rows)
    smallest = min(row[4] for row in rows)
    reproduced = max(row[2] for row in rows)
    print(f"  smallest margin in the warm-up: {smallest:.4f} m; ratios reproduced to "
          f"{reproduced:.1e}; wrote {out.relative_to(repo_root())}")
    return smallest >= 0.0 and reproduced <= REPRODUCED


def main(argv: list[str]) -> int:
    labels = argv or list(RUNS)
    good = [run(label) for label in labels]
    if not all(good):
        print("a level leaves its band in the warm-up, or a ratio differs from the archive")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

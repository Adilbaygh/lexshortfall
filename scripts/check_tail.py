#!/usr/bin/env python3
"""Do the leximin schedules leave the canal inside its limits after the horizon?

Every row of the programmes is written on the K = 240 steps of the horizon,
and the closed loop, although asymptotically stable, is slow: its spectral
radius of about 0.99985 per minute (results/tables/stability.csv) gives a
slowest mode that outlasts the horizon many times over. A schedule that keeps
every row inside the horizon could still leave the canal in a state from
which, with the draws back at their nominal values, a level, a gate flow, a
command or a storage leaves its limits later on. The programmes cannot see
that; this script looks.

For every supply level of a run at which a schedule exists, it rebuilds the
archived instance (and checks its SHA-256 digest against the record),
recomputes the leximin schedule B4 with the study's own code, and runs the
study's closed loop (lexshortfall.closedloop.simulate_closed_loop, with the
same law and the same preview) for EXTRA_STEPS steps beyond the horizon, the
draws having returned to nominal after the last block, as they do inside
the horizon. The first K steps must reproduce the response map. After them,
the script evaluates the canal rows C5 (gate flow), C5' (command), C6
(travel rate) and C7 (level band) and the delivery row C2 at every step,
and the storage rows C9 and C9' on every block after the last scheduled
one; the programmes impose the storage rows on the scheduled blocks only,
where the same recursion must reproduce them. Margins are in the units of
each row, and a negative margin is a violation. It also reports how long after
the horizon every level stays within 1 cm of the operating point. The exit
status is non-zero if the response map or the storage rows are not
reproduced, or if any margin after the horizon is negative.

Writes results/tables/<label>_tail.csv.

    python scripts/check_tail.py main cut2e3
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
from lexshortfall.closedloop import simulate_closed_loop  # noqa: E402
from lexshortfall.config import CONVEYANCE_EFFICIENCY  # noqa: E402
from lexshortfall.control import control_law  # noqa: E402
from lexshortfall.delivery import hold_matrix  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from check_digests import settings_of  # noqa: E402
from run_experiments import build, make_limits, scenario_for, write_csv  # noqa: E402

#: Steps simulated after the horizon: 30 days of one-minute steps, more
#: than six times the slowest time constant of the reference loop.
EXTRA_STEPS = 43_200

#: A level is said to have returned when it stays within this of the
#: operating point, m.
RETURNED_M = 0.01

#: Largest acceptable difference between the simulation and the response
#: map or the storage rows over the horizon.
REPRODUCED = 1.0e-9

HEADER = [
    "percent",
    "worst_B4",
    "ratio_mismatch",
    "map_mismatch",
    "margin_C2_m3_s",
    "margin_C5_m3_s",
    "margin_C5p_m3_s",
    "margin_C6_m3_s",
    "margin_C7_m",
    "margin_C9_m3",
    "margin_C9p_m3",
    "inside_margin_min",
    "level_high_at_horizon_m",
    "level_low_at_horizon_m",
    "level_peak_after_m",
    "level_at_end_m",
    "hours_to_1cm",
]


def two_sided_margin(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """Smallest distance to either limit; negative if a limit is crossed."""
    return float(np.min(np.minimum(high - values, values - low)))


def block_storage(programme, applied, offtake_applied, dt, blocks_total):
    """Pool storage relative to nominal at every block boundary, m^3.

    The recursion of lexshortfall.programme._storage_rows, evaluated on the
    simulated signals instead of written as rows: the volume that passed
    each gate (credited to the pool below it after the reach's transport
    lag), minus the volume passed on to the next pool, minus the volume
    delivered to the pool's user.
    """
    response = programme.response
    size, per_block = response.size, response.steps_per_block
    lags = response.transport_lag
    steps = applied.shape[0]
    inflow = np.zeros((size, blocks_total))
    delayed = np.zeros((size, blocks_total))
    drawn = np.zeros((size, blocks_total))
    for block in range(blocks_total):
        window = np.arange(block * per_block, (block + 1) * per_block)
        inflow[:, block] = dt * applied[window].sum(axis=0)
        drawn[:, block] = dt * offtake_applied[window].sum(axis=0)
        for pool in range(size):
            shifted = window - lags[pool]
            arrived = shifted[(shifted >= 0) & (shifted < steps)]
            if arrived.size:
                delayed[pool, block] = dt * applied[arrived, pool].sum()
    net = CONVEYANCE_EFFICIENCY * delayed - drawn
    net[1:] -= inflow[:-1]
    storage = np.zeros((size, blocks_total + 1))
    for block in range(blocks_total):
        storage[:, block + 1] = storage[:, block] + net[:, block]
    return storage


def check_point(record, network, plant, mapping, law):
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
    z = result.z
    archived = record["variants"]["B4"]["ratios"]
    ratio_mismatch = max(
        abs(float(value) - float(archived[name]))
        for name, value in zip(programme.ratio.names, result.ratios)
    )

    steps, blocks = mapping.steps, mapping.blocks
    per_block, size = mapping.steps_per_block, mapping.size
    total = steps + EXTRA_STEPS
    hold = hold_matrix(total, blocks, per_block)
    orders = programme.orders_at(z)
    offtake = np.zeros((total, size))
    for index, user in enumerate(scenario.users):
        offtake[:, user.node - 1] += hold @ orders[index]
    out = simulate_closed_loop(
        plant.loop, np.zeros(size), offtake, horizon=law.horizon, law=law
    )

    # the first K steps are the response map's
    map_mismatch = max(
        float(np.max(np.abs(out.levels[: steps + 1] - programme.levels_at(z)))),
        float(np.max(np.abs(out.commanded[:steps] - programme.commands_at(z)))),
        float(np.max(np.abs(out.applied[:steps] - programme.applied_at(z)))),
    )

    flow = np.array(limits.flow_bounds)
    command = np.array(limits.command_bounds)
    band = np.array(limits.level_band_m)
    travel = np.array(limits.travel_rate_m3_s)
    nominal = np.zeros(size)
    for user in scenario.users:
        nominal[user.node - 1] += user.nominal_m3_s

    def margins(first_step, last_step):
        """Margins of C2, C5, C5', C6 and C7 on steps [first, last)."""
        applied = out.applied[first_step:last_step]
        commanded = out.commanded[first_step:last_step]
        levels = out.levels[first_step + 1 : last_step + 1]
        delivered = nominal + out.offtake_applied[first_step:last_step]
        rate = np.abs(np.diff(out.applied[first_step - 1 : last_step], axis=0))
        return [
            float(np.min(delivered[:, nominal > 0])),
            two_sided_margin(applied, flow[:, 0], flow[:, 1]),
            two_sided_margin(commanded, command[:, 0], command[:, 1]),
            float(np.min(travel - rate)),
            two_sided_margin(levels, band[:, 0], band[:, 1]),
        ]

    tail = margins(steps, total)
    warm = limits.warm_up_steps
    inside = margins(1, steps)
    inside[4] = two_sided_margin(out.levels[warm : steps + 1], band[:, 0], band[:, 1])

    # storage on every block after the last scheduled one
    dt = scenario.dt_s
    blocks_total = total // per_block
    storage = block_storage(programme, out.applied, out.offtake_applied, dt, blocks_total)
    # on the scheduled blocks the recursion must give the programme's rows
    map_mismatch = max(
        map_mismatch,
        float(np.max(np.abs(storage[:, : blocks + 1] - programme.storage_at(z)))),
    )
    area = np.array(mapping.storage_area)
    pools = network.reaches
    nominal_storage = area * np.array([reach.pool.target_level_m for reach in pools])
    full_storage = area * np.array([reach.pool.canal_depth_m for reach in pools])
    later = np.arange(blocks, blocks_total + 1)
    c9 = float(np.min(np.minimum(
        (full_storage - nominal_storage)[:, None] - storage[:, later],
        storage[:, later] + nominal_storage[:, None],
    )))
    level_steps = out.levels.shape[0]
    mean_level = np.zeros((size, later.size))
    for column, block in enumerate(later):
        first = min(block * per_block, level_steps - per_block)
        mean_level[:, column] = out.levels[first : first + per_block].mean(axis=0)
    epsilon = area * limits.band_tolerance_m
    c9p = float(np.min(
        epsilon[:, None] - np.abs(storage[:, later] - area[:, None] * mean_level)
    ))

    deviation = np.max(np.abs(out.levels), axis=1)
    outside = np.nonzero(deviation >= RETURNED_M)[0]
    last_outside = int(outside[-1]) if outside.size else 0
    hours = max(0, last_outside + 1 - steps) / 60.0

    return [
        round(100 * record["fraction"]),
        float(result.ratios.min()),
        ratio_mismatch,
        map_mismatch,
        *tail,
        c9,
        c9p,
        float(min(inside)),
        float(np.max(out.levels[steps])),
        float(np.min(out.levels[steps])),
        float(np.max(deviation[steps + 1 :])),
        float(deviation[-1]),
        hours,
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
    network, plant, mapping = build(s["filter_order"], s["cutoff"], s["margin"])
    law = control_law(list(plant.design_models), plant.weights, horizon=mapping.steps)
    print(f"{label}: {len(records)} points with a schedule; {EXTRA_STEPS} steps "
          f"simulated after the horizon of {mapping.steps}")
    rows = []
    for record in sorted(records, key=lambda r: -r["fraction"]):
        started = time.time()
        row = check_point(record, network, plant, mapping, law)
        rows.append(row)
        print(
            f"  {row[0]:3d}%  B4 {row[1]:.10f} (archive {row[2]:.1e}, map {row[3]:.1e}); "
            f"after the horizon: C2 {row[4]:.3f}, C5 {row[5]:.3f}, C5' {row[6]:.3f}, "
            f"C6 {row[7]:.4f} m3/s, C7 {row[8]:.3f} m; storage C9 {row[9]:.0f}, "
            f"C9' {row[10]:.0f} m3; inside {row[11]:.1e}; levels at the horizon "
            f"{row[13]:+.3f} to {row[12]:+.3f} m, peak after it {row[14]:.3f} m, "
            f"{row[15]:.1e} m at the end, within 1 cm after {row[16]:.1f} h  "
            f"({time.time() - started:.0f} s)"
        )
    out = repo_root() / "results" / "tables" / f"{label}_tail.csv"
    write_csv(out, HEADER, rows)
    worst = min(min(row[4:11]) for row in rows)
    reproduced = max(row[3] for row in rows)
    print(f"  smallest margin after the horizon: {worst:.4g}; map and storage "
          f"reproduced to {reproduced:.1e}; wrote {out.relative_to(repo_root())}")
    return worst >= 0.0 and reproduced <= REPRODUCED


def main(argv: list[str]) -> int:
    labels = argv or ["main"]
    good = [run(label) for label in labels]
    if not all(good):
        print("A MARGIN AFTER THE HORIZON IS NEGATIVE OR THE MAP IS NOT REPRODUCED")
        return 1
    print("every margin after the horizon is non-negative")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

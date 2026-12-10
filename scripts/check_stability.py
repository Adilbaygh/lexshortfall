#!/usr/bin/env python3
"""Is the closed loop the programmes are built on asymptotically stable?

The response map (lexshortfall.plant.response_map) runs the closed loop for
a finite horizon, and the programmes are written on that horizon. A loop
that stays bounded for 240 steps and then drifts away would still give a
well-defined programme, so the horizon alone does not answer the question.
This script does.

With no offtake announced, the loop of lexshortfall.closedloop - third-order
plant, filter on every gate command, scalar observer per pool and the
extracted LQ law, with the same horizon as the study - is a linear
time-invariant recursion on a finite state: the last three levels of each
pool, the observer's estimates, the commands and the applied flows the
recursions still look back to, and the filter states. This script writes
one step of that recursion exactly as simulate_closed_loop writes it,
checks the two against each other on a free response, builds the state
matrix column by column, and reports its spectral radius. Delay buffers add
zero eigenvalues and nothing else; the offtake filter is left out because
the loop does not drive it, and its poles are the filter's own.

It also reports, for each third-order pool model, the poles besides the
integrator: the roots of z^2 - (alpha_1 + alpha_2) z + alpha_1.

The source's control problem has an infinite horizon; the study extracts
the law over the run's own 240 steps (lexshortfall.control.control_law),
as every closed-loop simulation of the study does. The gains of the check
gates do not depend on that horizon, but the gain of the head gate - the
one gate with an input weight - does, and with it the slowest mode. So
the second half of this script extracts the law over 480 and 720 steps,
rebuilds the response map with it (the same loop, run for the same 240
steps, with the longer preview padded with zeros), and solves the first
stage of B4 at the five supply levels of the reference run at which M1 was
computed: if the worst-off levels do not move, the truncation of the
horizon does not reach the reported results.

Writes results/tables/stability.csv (one row per filter checked) and
results/tables/law_horizon.csv (one row per extraction horizon).

    python scripts/check_stability.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lexshortfall.plant as plant_module  # noqa: E402
from lexshortfall.certificate import _digest  # noqa: E402
from lexshortfall.closedloop import simulate_closed_loop  # noqa: E402
from lexshortfall.leximin import LeximinError, max_min_level  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from lexshortfall.config import BLOCKS, DT_PLANT_S, SETTLE_MARGIN_STEPS  # noqa: E402
from lexshortfall.control import control_law  # noqa: E402
from lexshortfall.delivery import FilterSpec, memory_steps  # noqa: E402
from lexshortfall.network import corning_cascade  # noqa: E402
from lexshortfall.plant import build_plant, horizon_for  # noqa: E402
from lexshortfall.provenance import repo_root  # noqa: E402
from check_digests import settings_of  # noqa: E402
from run_experiments import build, make_limits, scenario_for, write_csv  # noqa: E402

#: The filters checked: the reference, the slower cut-off of the sensitivity
#: run, and the fourth-order filter, which is not among the runs because its
#: closed loop is not stable. The other runs share the reference loop.
FILTERS = (("main", 3, 3.0e-3), ("order4", 4, 3.0e-3), ("cut2e3", 3, 2.0e-3))

HEADER = [
    "label",
    "filter_order",
    "cutoff_rad_per_s",
    "states",
    "spectral_radius",
    "slowest_time_constant_min",
    "free_response_mismatch",
    "pool_pole_modulus_max",
]


class Loop:
    """One step of the free closed loop on an explicit, finite state."""

    def __init__(self, plant, law):
        self.loop = plant.loop
        self.law = law
        self.n = plant.loop.n_pools
        self.b, self.a = plant.loop.filter_spec.coefficients()
        self.order = max(len(self.b), len(self.a)) - 1
        self.gain = plant.loop.gain
        design = plant.loop.design_pools
        self.lag_cmd = max(
            [law.lag]
            + [p.tau + p.tau_bar for p in design]
            + [p.tau_bar for p in design]
        ) + 1
        self.lag_app = max(p.tau for p in plant.loop.plant_pools) + 3
        n = self.n
        self.sizes = [3 * n, n, self.lag_cmd * n, self.lag_app * n, self.order * n]
        self.dim = sum(self.sizes)

    def split(self, x):
        n, parts, start = self.n, [], 0
        for size in self.sizes:
            parts.append(x[start : start + size])
            start += size
        lev, est, cmd, app, flt = parts
        return (
            lev.reshape(3, n),
            est.copy(),
            cmd.reshape(self.lag_cmd, n),
            app.reshape(self.lag_app, n),
            flt.reshape(n, self.order),
        )

    def join(self, lev, est, cmd, app, flt):
        return np.concatenate(
            [lev.ravel(), est.ravel(), cmd.ravel(), app.ravel(), flt.ravel()]
        )

    def step(self, x):
        """Advance the state by one step, as simulate_closed_loop does."""
        n, law = self.n, self.law
        lev, est, cmd, app, flt = self.split(x)

        # 1. command from the a priori estimate and the command history
        history = cmd[: law.lag]
        command = law.k_levels @ est + law.k_history @ history.ravel()

        # 2. filter the command, channel by channel
        applied = np.zeros(n)
        new_flt = np.zeros_like(flt)
        for i in range(n):
            value, new_flt[i] = signal.lfilter(
                self.b, self.a, [command[i]], zi=flt[i]
            )
            applied[i] = value[0]

        # applied flow k steps ago, k = 0 being the current step
        def app_ago(k, i):
            return applied[i] if k == 0 else app[k - 1, i]

        def drawn_ago(k, i):
            return app_ago(k, i - 1) if i >= 1 else 0.0

        # 3. the third-order plant
        new_level = np.zeros(n)
        for i, pool in enumerate(self.loop.plant_pools):
            b1, b2, b3 = pool.b
            c1, c2, c3 = pool.c
            a1, a2 = pool.alpha
            tau = pool.tau
            y0, y1, y2 = lev[0, i], lev[1, i], lev[2, i]
            new_level[i] = (
                b1 * app_ago(tau, i)
                - b2 * app_ago(tau + 1, i)
                + b3 * app_ago(tau + 2, i)
                - c1 * drawn_ago(0, i)
                + c2 * drawn_ago(1, i)
                - c3 * drawn_ago(2, i)
                + y0
                + a1 * (y0 - 2.0 * y1 + y2)
                + a2 * (y0 - y1)
            )

        # command k steps ago, k = 0 being the current step
        def cmd_ago(k, i):
            return command[i] if k == 0 else cmd[k - 1, i]

        # 4. correct on the measurement y[t], then predict
        corrected = est + self.gain * (lev[0] - est)
        new_est = np.zeros(n)
        for i, pool in enumerate(self.loop.design_pools):
            outflow = cmd_ago(pool.tau_bar, i - 1) if i >= 1 else 0.0
            new_est[i] = (
                corrected[i]
                + pool.b[0] * cmd_ago(pool.tau + pool.tau_bar, i)
                - pool.c[0] * outflow
            )

        new_lev = np.vstack([new_level, lev[0], lev[1]])
        new_cmd = np.vstack([command, cmd[:-1]])
        new_app = np.vstack([applied, app[:-1]])
        return self.join(new_lev, new_est, new_cmd, new_app, new_flt)

    def matrix(self):
        columns = [self.step(e) for e in np.eye(self.dim)]
        return np.array(columns).T


def check(label: str, order: int, cutoff: float) -> list:
    spec = FilterSpec(order=order, cutoff_rad_per_s=cutoff, sample_time_s=DT_PLANT_S)
    margin = max(SETTLE_MARGIN_STEPS, memory_steps(spec))
    steps = horizon_for(BLOCKS, margin=margin)
    plant = build_plant(corning_cascade(), spec)
    law = control_law(list(plant.design_models), plant.weights, horizon=steps)
    loop = Loop(plant, law)

    # the explicit step against the study's own simulation, on a free response
    rng = np.random.default_rng(0)
    y0 = rng.uniform(-0.1, 0.1, size=loop.n)
    reference = simulate_closed_loop(
        plant.loop, y0, np.zeros((steps, loop.n)), law=law
    ).levels
    state = loop.join(
        np.vstack([y0, y0, y0]),
        y0.copy(),
        np.zeros((loop.lag_cmd, loop.n)),
        np.zeros((loop.lag_app, loop.n)),
        np.zeros((loop.n, loop.order)),
    )
    mine = [y0]
    for _ in range(steps):
        state = loop.step(state)
        mine.append(loop.split(state)[0][0].copy())
    mismatch = float(np.max(np.abs(np.array(mine) - reference)))

    a = loop.matrix()
    eig = np.linalg.eigvals(a)
    radius = float(np.max(np.abs(eig)))
    tau_min = (
        float(-DT_PLANT_S / np.log(radius) / 60.0) if 0.0 < radius < 1.0 else float("inf")
    )

    pole_max = 0.0
    for pool in plant.plant_models:
        a1, a2 = pool.alpha
        roots = np.roots([1.0, -(a1 + a2), a1])
        pole_max = max(pole_max, float(np.max(np.abs(roots))))

    print(
        f"  {label:7s} order {order}, cut-off {cutoff:.0e} rad/s: {loop.dim} states, "
        f"spectral radius {radius:.6f} (slowest time constant {tau_min:.1f} min), "
        f"free response reproduced to {mismatch:.1e} m; "
        f"pool poles besides the integrator at most {pole_max:.4f} in modulus"
    )
    return [label, order, cutoff, loop.dim, radius, tau_min, mismatch, pole_max]


#: Extraction horizons compared with the study's own (the run length).
HORIZONS = (480, 720)

#: The reference run's points at which M1 was computed (Table 2).
PERCENTS = (50, 45, 40, 35, 30)

HORIZON_HEADER = ["horizon", "head_gate_level_gain", "spectral_radius"] + [
    f"B4_level_{p}" for p in PERCENTS
] + ["largest_change"]


def mapping_with_law(plant, law, blocks=BLOCKS, margin=SETTLE_MARGIN_STEPS):
    """lexshortfall.plant.response_map, with a law of any horizon.

    The study's function insists that the law's horizon equals the run
    length, which is what the study does; here the run stays 240 steps
    long and only the law's preview is longer. Everything else is the
    same code path, which the comparison at 240 steps checks bit for bit.
    """
    P = plant_module
    size, steps_per_block = plant.size, P.STEPS_PER_BLOCK
    steps = horizon_for(blocks, steps_per_block, margin)
    start = np.zeros(size)

    def run(offtake):
        return simulate_closed_loop(plant.loop, start, offtake, horizon=law.horizon, law=law)

    base = run(np.zeros((steps, size)))
    levels0 = base.levels.reshape(-1).copy()
    commands0 = base.commanded.reshape(-1).copy()
    applied0 = base.applied.reshape(-1).copy()
    hold = P.hold_matrix(steps, blocks, steps_per_block)
    levels = np.zeros(((steps + 1) * size, size * blocks))
    commands = np.zeros((steps * size, size * blocks))
    applied = np.zeros((steps * size, size * blocks))
    for node in range(1, size + 1):
        for block in range(blocks):
            offtake = np.zeros((steps, size))
            offtake[:, node - 1] = hold[:, block]
            out = run(offtake)
            index = (node - 1) * blocks + block
            levels[:, index] = out.levels.reshape(-1) - levels0
            commands[:, index] = out.commanded.reshape(-1) - commands0
            applied[:, index] = out.applied.reshape(-1) - applied0
    return P.ResponseMap(
        levels=levels, commands=commands, applied=applied,
        baseline_levels=levels0, baseline_commands=commands0, baseline_applied=applied0,
        delivery=P.delivery_operator(plant.filter_spec, steps, blocks, steps_per_block),
        steps=steps, blocks=blocks, steps_per_block=steps_per_block, size=size,
        transport_lag=tuple(int(pool.tau) for pool in plant.plant_models),
        storage_area=P.storage_areas(plant),
        filter_order=int(plant.filter_spec.order),
        filter_cutoff_rad_per_s=float(plant.filter_spec.cutoff_rad_per_s),
        control_signature=P.control_signature(plant),
    )


def worst_off_levels(network, mapping, records, check_digest=False):
    levels = []
    for percent in PERCENTS:
        record = records[percent]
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
        if check_digest:
            stored = (record.get("certificate") or {}).get("digest")
            if stored and _digest(programme) != stored:
                raise SystemExit(f"{percent}%: the rebuilt instance does not match the archive")
        try:
            levels.append(max_min_level(programme.ratio))
        except LeximinError:
            levels.append(None)  # no schedule exists
    return levels


def horizons() -> list:
    folder = repo_root() / "results" / "scan" / "main"
    records = {}
    for path in sorted(folder.glob("Q*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[round(100 * record["fraction"])] = record
    missing = [p for p in PERCENTS if p not in records]
    if missing:
        raise SystemExit(f"main: no records at {missing} per cent")

    network, plant, mapping = build(3, 3.0e-3, SETTLE_MARGIN_STEPS)
    steps = horizon_for(BLOCKS, margin=SETTLE_MARGIN_STEPS)
    reference = control_law(list(plant.design_models), plant.weights, horizon=steps)
    copy = mapping_with_law(plant, reference)
    same = max(
        float(np.max(np.abs(copy.levels - mapping.levels))),
        float(np.max(np.abs(copy.commands - mapping.commands))),
        float(np.max(np.abs(copy.applied - mapping.applied))),
    )
    print(f"\nExtraction horizon of the law (reference filter); the copy of the "
          f"response map reproduces the study's to {same:.1e}")
    rows = []
    for horizon in (steps,) + HORIZONS:
        started = time.time()
        law = reference if horizon == steps else control_law(
            list(plant.design_models), plant.weights, horizon=horizon
        )
        current = mapping if horizon == steps else mapping_with_law(plant, law)
        found = worst_off_levels(network, current, records, check_digest=horizon == steps)
        radius = float(np.max(np.abs(np.linalg.eigvals(Loop(plant, law).matrix()))))
        head_gain = float(np.abs(law.k_levels[-1]).sum())
        rows.append([horizon, head_gain, radius] + found)
        shown = "  ".join(
            f"{p}%: {'no schedule' if v is None else f'{v:.10f}'}" for p, v in zip(PERCENTS, found)
        )
        print(f"  {horizon:4d} steps: head-gate level gain {head_gain:.3f}, spectral radius "
              f"{radius:.6f}; lambda(B4) {shown}  ({time.time() - started:.0f} s)")
    # computed here in full precision: the table keeps ten digits only
    base = rows[0][3:]
    worst = 0.0
    for row in rows:
        change = 0.0
        for a, b in zip(base, row[3:]):
            if (a is None) != (b is None):
                change = float("inf")
            elif a is not None:
                change = max(change, abs(a - b))
        row.append(change)
        worst = max(worst, change)
    print(f"  largest change of a worst-off level: {worst:.1e}")
    return rows, same, worst


def main() -> int:
    print("Closed-loop stability, free response with no offtake announced")
    rows = [check(*entry) for entry in FILTERS]
    out = repo_root() / "results" / "tables" / "stability.csv"
    write_csv(out, HEADER, rows)
    print(f"wrote {out.relative_to(repo_root())}")
    exact = all(row[6] < 1e-9 for row in rows)
    unstable = [row[0] for row in rows if row[4] >= 1.0]

    horizon_rows, same, worst = horizons()
    out = repo_root() / "results" / "tables" / "law_horizon.csv"
    write_csv(out, HORIZON_HEADER, horizon_rows)
    print(f"wrote {out.relative_to(repo_root())}")

    print("\nstep reproduced" if exact else "\nSTEP MISMATCH", end="; ")
    print("map reproduced" if same == 0.0 else "MAP MISMATCH", end="; ")
    print("unstable loops: " + (", ".join(unstable) if unstable else "none"), end="; ")
    print(f"worst-off levels move by at most {worst:.1e} with the horizon")
    return 0 if (exact and same == 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

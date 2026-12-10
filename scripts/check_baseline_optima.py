#!/usr/bin/env python3
"""How far does each baseline's worst-off user move across its own optima?

A baseline is reported by one schedule, but for several of them the
criterion does not pick one schedule: it picks a set, and a solver left
to itself returns whichever member its pivoting reaches.

* B1 is the feasible schedule nearest to ordering as usual in the
  one-norm, and one-norm projections onto a polytope are often a face.
* B2 is the same, towards B1's schedule brought a block forward.
* B5 minimises the spread of rho, and a spread does not change when every
  fraction moves up or down together; where the spread can be brought to
  zero, every equal split is optimal, B4's own included.
* B3 maximises a sum, which can tie along a face as well.

:mod:`lexshortfall.baselines` therefore reports each of them by the
lexicographically fairest member of its own optimal set, and returns with
it the lowest and highest worst-off fraction over the whole set and what
the solver's first pick gave. This script prints those three numbers for
every alternative at the points asked for, next to B4, so that the range
a criterion leaves open can be read against the number reported for it.
The ranges are properties of the criteria on this canal; which member a
solver's first pick lands on is not, and is shown only to make that
visible.

    python scripts/check_baseline_optima.py
    python scripts/check_baseline_optima.py --only 0.95 0.7 0.5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lexshortfall.baselines import solve_all  # noqa: E402
from lexshortfall.programme import assemble  # noqa: E402
from run_experiments import (  # noqa: E402
    CUTOFF_RAD_PER_S,
    FILTER_ORDER,
    build,
    make_limits,
    scenario_for,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", type=float, default=[0.95, 0.70, 0.50])
    args = parser.parse_args(argv)

    network, _, mapping = build(FILTER_ORDER, CUTOFF_RAD_PER_S)
    limits = make_limits(network)
    for fraction in args.only:
        clock = time.perf_counter()
        programme = assemble(scenario_for(fraction, network, limits), mapping)
        found = solve_all(programme)
        print(
            f"Q = {fraction:.0%}   B4 worst {found['B4'].worst:.4f}   "
            f"({time.perf_counter() - clock:.0f}s)",
            flush=True,
        )
        for code in ("B1", "B2", "B3", "B5"):
            answer = found[code]
            low, high = answer.detail["worst_range"]
            note = "   given B1's schedule" if code == "B2" else ""
            if code == "B5":
                note = f"   least spread of rho {answer.objective:.4f}"
            print(
                f"   {code}  reported {answer.worst:.4f}   first pick "
                f"{answer.detail['first_pick_worst']:.4f}   over its optimal set "
                f"[{low:.4f}, {high:.4f}]{note}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

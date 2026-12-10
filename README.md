# LexShortfall

Reproducibility package for the study *Decomposing the Worst-Off User's Water
Shortfall in an Automated Irrigation Canal by Linear Programming*.

The study asks a single question: when an irrigation canal cannot serve every
request in full, **who goes short, and by how much?** Fairness is measured on
the volume a user actually receives within an agreed delivery window, after the
low-pass filter of the existing control layer, not on the volume that was
scheduled. Schedules are reshaped *before* the filter; the structured LQ
controller and the filter itself are left untouched. Nested relaxations bound
the worst-off user's level with solver-independent verified bounds and say how
much of the shortfall the water, the filter, the canal and the control law
take, and every statement that requests cannot be filled carries a Farkas
certificate checked in exact rational arithmetic.

All numbers, tables and figures in the article are produced by the scripts
below and written to `results/`.

## Requirements

* Python >= 3.11
* The pinned dependency set in `requirements-lock.txt`

## Install

```
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements-lock.txt
pip install -e .
```

`requirements-lock.txt` pins the exact versions that produced `results/`;
`requirements.txt` lists the direct dependencies with lower bounds only, for
work with other versions.

## Tests

```
python -m pytest                  # the permanent suite, as used while working
python -m pytest -m ""            # everything, the slow end-to-end solves included
```

The default run leaves out the handful of end-to-end solves that take
minutes each; pytest reports how many tests it deselected.

## Reported objects

Every number, table and figure reported in the article is produced by one of
the scripts below and written to `results/` or `DATA/`.

| Object | Produced by | Written to |
|---|---|---|
| Environment record | `scripts/record_environment.py` | `results/environment.json` |
| Model inputs, with provenance and citations | `scripts/build_data.py` | `DATA/` |
| Scarcity scan and sensitivity runs | `scripts/run_experiments.py` | `results/scan/<label>/` |
| Source-limited ceiling of M0, checked against every scan point, and the slope programme's solution step by step | `scripts/check_source_ceiling.py` | `results/tables/<label>_ceiling.csv`, `results/tables/<label>_ceiling_profile.csv` |
| Converse verified bounds on the gap between M0 and B4 at every point of the reference scan, so that the gap is bracketed from both sides | `scripts/check_two_sided.py` | `results/tables/main_bracket.csv` |
| Closed-loop stability for the filters of the study and for the fourth-order filter that it does not use, and the worst-off levels of the reference run with the control law computed over longer horizons | `scripts/check_stability.py` | `results/tables/stability.csv`, `results/tables/law_horizon.csv` |
| Volume counted as service by each alternative, against the ceiling of Theorem 2.3(a) | `scripts/check_volume.py` | `results/tables/<label>_volume.csv` |
| The leximin schedules of the reference run and of the run with the slower cut-off, simulated for 30 days beyond the horizon with the draws at nominal: the margin of every canal row and of C2 after the horizon, and how long the levels take to return to within 1 cm of the operating point | `scripts/check_tail.py` | `results/tables/main_tail.csv`, `results/tables/cut2e3_tail.csv` |
| The levels of the leximin schedules of all eleven runs in the first steps, where C11 leaves C7 out while the feed-forward settles: their smallest distance to the band of C7 | `scripts/check_warm_up.py` | `results/tables/<label>_warmup.csv` |
| Every Farkas certificate of the eleven runs checked again in exact arithmetic, and which supports are irreducible: the equations of the alternative polyhedron restricted to each support, solved exactly, and the bounds the check uses beyond the support | `scripts/check_minimality.py` | `results/tables/certificates_minimality.csv` |
| Paper tables (scan, shortfall split, certificates, sensitivity) | `scripts/make_tables.py` | `results/tables/table*.md` (the LaTeX copies are not published) |
| Figures (scan, source-limited ceiling, who goes short) | `scripts/make_figures.py` | `results/figures/` |
| Journal readiness check | `scripts/check_submission.py` | printed, not stored |

The other published scripts re-derive or measure what the archive and the
article rely on, and print their answer:

| Script | What it shows |
|---|---|
| `scripts/check_digests.py` | Every archived certificate digest recomputed from the settings its record carries, and no digest shared by two runs with different settings |
| `scripts/check_tie_break.py` | How much the final tie-break stage (the least total gate movement) decides: one programme solved by two simplex variants, with and without it |
| `scripts/check_baseline_optima.py` | How far each alternative's worst-off fraction moves across its own optimal set, beside the fairest member that is reported |
| `scripts/check_duals.py` | The dual prices of every stage side by side at one supply level, to show which ones the shortfall report quotes |
| `scripts/check_storage_band.py` | How wide the band C9' that reconciles the two storage accounts has to be, measured rather than assumed |
| `scripts/check_one_at_a_time.py` | Why the elastic search relaxes the constraint families together rather than one at a time |

## Reproducing everything

From the repository root, in this order. These are the commands that
produced the archive in `results/`.

```
python scripts/record_environment.py
python scripts/build_data.py

python scripts/run_experiments.py --label main --fresh --skip M1
python scripts/run_experiments.py --label main --only 0.5 0.45 0.4 0.35 0.3 --bound-level-only --time-limit 300 --bound-tolerance 1e-9

python scripts/run_experiments.py --label cut2e3   --fresh --skip M1 --cutoff 0.002
python scripts/run_experiments.py --label budget   --fresh --skip M1 --overshoot 0.5
python scripts/run_experiments.py --label kappa125 --fresh --skip M1 --outlet-headroom 1.25
python scripts/run_experiments.py --label kappa200 --fresh --skip M1 --outlet-headroom 2.0
python scripts/run_experiments.py --label head008  --fresh --skip M1 --gate-head 0.08
python scripts/run_experiments.py --label head020  --fresh --skip M1 --gate-head 0.20
python scripts/run_experiments.py --label band010  --fresh --skip M1 --band 0.10
python scripts/run_experiments.py --label band025  --fresh --skip M1 --band 0.25
python scripts/run_experiments.py --label cap090   --fresh --skip M1 --cap-scale 0.9
python scripts/run_experiments.py --label cap110   --fresh --skip M1 --cap-scale 1.1

python scripts/check_source_ceiling.py
python scripts/check_two_sided.py
python scripts/check_stability.py
python scripts/check_volume.py
python scripts/check_tail.py main cut2e3
python scripts/check_warm_up.py
python scripts/check_minimality.py
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/check_digests.py
python scripts/check_submission.py
```

The first scan command solves every criterion and relaxation at fifteen
supply levels except the free-gate bound M1, which is by far the largest
programme; the second adds M1 at the five levels from 50 down to 30 per cent
— those at which the leximin falls measurably below M0, and the one at which
no schedule exists — and leaves everything else in place. The ten runs
after it are the sensitivity runs, one setting changed in each. A
fourth-order filter is not among them: with the same design procedure its
closed loop is not stable (`scripts/check_stability.py`), so a scan with it
would describe the programme over its horizon rather than a canal that
could be operated. On the
author's computer (Windows 10, Python 3.13.5, the versions in
`requirements-lock.txt`), run one after another, the whole sequence took a
little over six hours: the main scan 32 minutes, M1 25, and the ten
sensitivity runs just over five hours, 27 to 38 minutes each.

The scan writes each supply level the moment that level finishes, so a run
stopped half way leaves a usable archive and the tables rebuild from
whatever points are present. The last command ends with a single line
saying whether every machine-checkable requirement is met; the checks that
read the manuscript report PENDING here, because the manuscript is not
part of this package.

## Accuracy

The worst-off level - the first lexicographic stage, on which every
comparison in the article rests - does not depend on the saturation
tolerance `eps_sat`, and the schedule returned keeps every user within
`eps_sat` of a level at least that high (Proposition 2.1 of the article).
The `accuracy_bound` stored with each leximin result, `n_users * eps_sat`,
adds up the tolerances that the later stages and the tie-break spend: it is
an account of the procedure, not a proven bound on the distance from the
true lexicographic optimum, and the later levels are checked numerically
only. Solver-independent statements are made by the verified bounds and the
Farkas certificates, which concern the stored programme with its
floating-point data read as exact rational numbers.

The flag `minimal` that the scan archives with each certificate holds only
for the exact vertices. For the other certificates the support that
`lexshortfall.farkas` lists is not infeasible by itself - the exact check
also uses the bounds of variables outside it - so the test behind the flag,
which drops one piece of the support at a time, proves nothing.
`scripts/check_minimality.py` recomputes the status of every support from
the archive, and the article and `scripts/make_tables.py` use that instead;
the module still computes the flag as before, so that the archive stays
reproducible from the code, and its documentation says which certificates
the flag holds for.

## Determinism

The same inputs produce byte-identical outputs. This relies on three rules:

1. Anything whose order is incidental is sorted before it is written.
2. The solver, its version and its options are frozen in
   `src/lexshortfall/config.py`; they are recorded in `results/environment.json`
   on every run.
3. All text output is written with `"\n"` pinned and JSON keys sorted.

Determinism was checked: at every solved supply level two
independent runs of the tie-break stage agree to `0.000e+00` in the
Euclidean norm, and the value is stored in each result file. The claim
holds on one machine only. The `B1`
baseline is an L1 projection whose optimal face is multi-vertex at tight
points, so it can land on a different vertex at the same L1 distance on a
different platform; `B4` and `B5` agree across platforms exactly.

The results were computed before this repository was published as a
single commit. The reference run and the first eight sensitivity runs were
computed twice, and the two computations agree in every field but the
solve times. The two headroom runs were added later and computed once,
with the same library code. The free-gate bound M1 at the five supply
levels of the reference run was computed once more after the free-gate
programme was given the level at the horizon and its band; its first-stage
level changed by at most `4.4e-16`, and no other field of the records
changed. The status of every Farkas certificate,
`results/tables/certificates_minimality.csv`, was computed afterwards from
the archived records by `scripts/check_minimality.py`. Apart from
docstrings and a results viewer that took no part in these computations,
the library published here is the code that produced every result file.
`results/environment.json` was recorded again for the published commit, on
the same computer and with the same library versions.

## Layout

```
src/lexshortfall/  the library
scripts/           computation scripts and the published checks
DATA/              model inputs, provenance and citations
results/           result JSON, tables and figures
tests/             permanent tests, never deleted
```

## Data

`DATA/` holds every input the model takes, exported from the source so the
canal behind `results/` can be read without opening a Python module. Each
block carries one of four provenance labels: **observed** (published in
another source, with the citation stored beside the numbers), **derived**
(computed from something observed by a stated formula), **assumed** (chosen
by this study because no published value was found), **measured** (read off
this study's own model rather than chosen; only the storage reconciliation
band, measured by `scripts/check_storage_band.py`). The canal geometry comes
from Bonet et al. (2025), *Water* **17**(9):1368, `doi:10.3390/w17091368`,
CC BY, with target depths from Litrico & Fromion (2004). No confidential or
person-level data is used anywhere in this study.

`tests/test_data_export.py` rebuilds every exported value from the model
objects and fails with the name of any field that differs.

## Licence

The **code** — everything under `src/`, `scripts/` and `tests/` — is
released under the MIT licence; see `LICENSE`.

The **data and results** — everything under `DATA/` and `results/` — are
released under Creative Commons Attribution 4.0 International
(CC BY 4.0); see `LICENSE-DATA`. This is also the licence of the published
canal geometry this study builds on, so reuse of these files should cite
both this package and Bonet et al. (2025).

## Citation

The machine-readable form is `CITATION.cff`. In prose:

> Kudaybergenov, A. (2026). *LexShortfall: decomposing the worst-off
> user's water shortfall in an automated irrigation canal by linear programming*
> (Version 1.0.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25072847

The DOI `10.5281/zenodo.25072847` is reserved on Zenodo and resolves once the record is
published; `CITATION.cff` carries the same DOI. The
archived file is built with `git archive` from the release tag. Its MD5
checksum is published beside the file on Zenodo and in this README, in the
commit that follows the tag:

```
git archive --format=zip --prefix=lexshortfall-1.0.0/ \
    -o lexshortfall-1.0.0.zip v1.0.0
```

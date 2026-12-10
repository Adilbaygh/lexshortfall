# results

All results reported in the article are written here by the scripts; no file
is edited by hand.

* `environment.json` - the machine, the operating system, the library
  versions, the frozen solver configuration, and the published commit,
  whose library code produced the run (see Determinism in the README).
* `scan/<label>/Q<pct>.json` - one file per scarcity point, written by
  `scripts/run_experiments.py` the moment that point finishes. Everything
  the pre-registration said would be reported is in it: the fractions of
  every variant, the lexicographic stage levels and who saturated at each,
  the structural ceilings, the binding constraint families with their
  shadow prices, the elastic relaxation in its own units, the certificate
  and its digest, and how long each solve took. Added after the
  pre-registration and kept in the same files: the schedule-only
  relaxation M0 among the variants, the split of the worst-off user's
  shortfall (`shortfall_split`) and the Farkas certificates (`farkas`).
  `main` is the pre-registered scan; any other label is a sensitivity run
  and says in its own files what was changed.
* `tables/` - one CSV per reported table, rebuilt from the files above on
  every run, so they are complete whether the scan ran in one sitting or
  five. The `.md` copies carry the reported numbers in the wording the
  article uses.
* `figures/` - one PDF and one PNG per reported figure, produced from the
  files above by `scripts/make_figures.py`, with `captions.md` beside them.
  Every figure is drawn at the 155 mm text width of the journal's template.
  The **PDF is the vector figure the manuscript includes**; the PNG, at
  600 dpi and RGB, is the raster copy for a submission system that asks for
  one.

The scripts that draw the figures and build the tables are published with
the results, and the tables are derived from the scan files.

## What a missing number means here

Each point has one of three verdicts. It is
**solved** (a schedule exists and the numbers come from it), **infeasible**
(no schedule exists, and the solver proved it), or **undecided** (the solver
returned no verdict at all). An undecided point has no computed value and is not counted as infeasible. A field that has no computed number is
written as `null`, not as zero or `NaN`, so every file is valid strict JSON.

## Licence

The files in this directory are released under Creative Commons Attribution
4.0 International (CC BY 4.0); see `LICENSE-DATA` in the repository root.

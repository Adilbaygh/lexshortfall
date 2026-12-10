# DATA

Every input the model takes, exported from the source so that the canal
behind `results/` can be read without opening a Python module.

| File | What it holds |
|---|---|
| `corning_canal.csv` | The published canal as a table, one row per reach |
| `inputs.json` | Everything, with each block's citation and provenance label |

## Provenance labels

Each block in `inputs.json` carries one of four labels:

- **observed** - published in another source and cited. The canal geometry,
  the offtakes and the check flows are all observed, and the citation is
  in the file.
- **derived** - computed from something observed by a stated formula. The
  conveyance capacity of each reach is the uniform discharge at full
  supply level; each check gate's discharge is the published gate table
  read at an assumed head drop; the level band is the canal depth minus
  the target level.
- **assumed** - chosen by this study because no published value was found.
  The head the gates are rated at, the gate travel rate, the warm-up, the
  outlet headroom, the delivery window and the filter are assumed, and
  every result that depends on them says so.
- **measured** - obtained by running the model of this study, not chosen.
  The only such value is the width of the band that reconciles the two
  storage accounts, computed by `scripts/check_storage_band.py`.

## How these files are produced

The code is the reference. `scripts/build_data.py` writes these files from
the model objects, and `tests/test_data_export.py` rebuilds every value and
fails if the files and the model disagree.

Regenerate with:

    python scripts/build_data.py

## Licence and attribution

These files are released under Creative Commons Attribution 4.0
International (CC BY 4.0); the statement is in `LICENSE-DATA` in the
repository root. CC BY is also the licence of the published canal geometry
this study builds on. Anyone reusing these files should cite this package
**and** the source of the geometry, which `inputs.json` names in full beside
the numbers it applies to.

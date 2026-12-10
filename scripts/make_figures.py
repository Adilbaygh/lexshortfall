#!/usr/bin/env python3
"""Draw the paper's figures from the result tables, and nothing else.

Every number here is read from ``results/tables/*.csv``. Nothing is typed
in, nothing is smoothed or interpolated between scan points, and a point
with no verdict is drawn as absent rather than as a value. The numbers a
caption quotes are read from the same files. Rerun this after any scan (and
after ``check_source_ceiling.py``, which writes the profiles of Figure 2) and
the figures follow the archive.

What the journal asks for
-------------------------
The Eurasian Journal of Mathematical and Computer Applications asks for
figures of at least 300 dpi, 600 dpi for line art, and typesets on a text
block 155 mm wide (``\\textwidth=155mm`` in its template). So each figure is
drawn at that width and written twice:

* ``.pdf`` - vector, what the manuscript includes;
* ``.png`` at 600 dpi, RGB - for a submission system that wants raster.

``captions.md`` is written beside them with each caption in the wording the
manuscript uses, so a caption cannot drift from the picture it describes.

Every series is identifiable without colour - dash and marker carry it and
colour only helps - so the figures survive greyscale print.

    python scripts/make_figures.py            all of them
    python scripts/make_figures.py --only 2
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lexshortfall.provenance import repo_root  # noqa: E402

MM = 1.0 / 25.4
TEXT = 155.0 * MM     # the template's \textwidth
REFERENCE = "main"
#: The runs whose verified gap Figure 1(b) draws: the reference and the three
#: whose gap appears at a different supply level. The fourth-order filter is
#: not among the runs: its closed loop is not stable
#: (scripts/check_stability.py).
GAP_RUNS = ("main", "cut2e3", "kappa125", "kappa200")
#: The filters Figure 2(b) compares, by the run that carries each.
FILTER_RUNS = ("main", "cut2e3")
#: How a caption counts runs.
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 10: "ten", 11: "eleven",
                12: "twelve"}


def runs_in_archive() -> int:
    """The number of runs whose records are in results/scan."""
    scan = repo_root() / "results" / "scan"
    return sum(1 for path in scan.iterdir() if path.is_dir() and any(path.glob("Q*.json")))
#: The supply level at which Figure 3 shows every user.
SHOWN = 40
GAP_SHOWN = 1.0e-6

STYLE = {
    "B1": dict(color="#2a78d6", ls="-", marker="o", label="B1 unchanged order"),
    "B2": dict(color="#eb6834", ls="--", marker="s", label="B2 one block early"),
    "B3": dict(color="#1baf7a", ls=":", marker="^", label="B3 utilitarian"),
    "B5": dict(color="#e87ba4", ls="-.", marker="v", label="B5 least spread"),
    "B4": dict(color="#0b0b0b", ls="-", marker="D", label="B4 leximin (proposed)"),
}
ORDER = ("B1", "B2", "B3", "B5", "B4")
RUN_STYLE = {
    "main": dict(color="#0b0b0b", ls="-", marker="D", label="reference"),
    "order4": dict(color="#2a78d6", ls="--", marker="s", label="filter order 4"),
    "cut2e3": dict(color="#eb6834", ls="-.", marker="^", label="cut-off 0.002 rad/s"),
    "kappa125": dict(color="#1baf7a", ls=":", marker="v", label=r"$\kappa=1.25$"),
    "kappa200": dict(color="#e87ba4", ls=(0, (5, 1, 1, 1)), marker="o", label=r"$\kappa=2$"),
}

INK = "#0b0b0b"
MUTED = "#6d6b66"
GRID = "#e1e0d9"
NOTHING = "#efeeea"   # where no schedule exists
SHADE = "#d9d8d2"


def house_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.edgecolor": "#a9a8a0",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.2,
        "legend.frameon": False,
        "figure.dpi": 600,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.h_pad": 0.02,
    })


# ---------------------------------------------------------------------------
# Reading the archive
# ---------------------------------------------------------------------------


def rows_of(label: str, kind: str) -> list[dict]:
    path = repo_root() / "results" / "tables" / f"{label}_{kind}.csv"
    if not path.exists():
        raise SystemExit(f"no such table: {path}. Run the scan and the checks first.")
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def worst(label: str) -> dict[str, dict[int, float]]:
    """``{code: {percent: worst}}`` for the points that have a number."""
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for row in rows_of(label, "summary"):
        if row["status"] in ("solved", "level only") and row["worst"] not in ("", None):
            out[row["code"]][int(row["percent"])] = float(row["worst"])
    return out


def gaps(label: str) -> dict[int, float]:
    return {int(r["percent"]): float(r["proved_gap"]) for r in rows_of(label, "split")}


def line(label: str) -> dict:
    rows = rows_of(label, "ceiling")
    return {"beta": float(rows[0]["beta"]), "water": float(rows[0]["water_balance"])}


def profile(label: str) -> dict[str, list[float]]:
    rows = rows_of(label, "ceiling_profile")
    return {key: [float(r[key]) for r in rows] for key in ("minute", "share", "held", "delivered")}


def shares(label: str, percent: int) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for row in rows_of(label, "ratios"):
        if int(row["percent"]) == percent:
            number = re.search(r"(\d+)", row["user"])
            out[row["code"]][int(number.group(1))] = float(row["ratio"])
    return out


def series(points: dict[int, float]) -> tuple[list[int], list[float]]:
    keys = sorted(points)
    return keys, [points[k] for k in keys]


def tidy(axis, xlabel=None, ylabel=None, grid="y") -> None:
    axis.grid(True, axis=grid, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    if xlabel:
        axis.set_xlabel(xlabel)
    if ylabel:
        axis.set_ylabel(ylabel)


def tag(axis, letter: str) -> None:
    axis.set_title(f"({letter})", loc="left", fontweight="bold")


def save(figure, stem: str) -> list[Path]:
    out = repo_root() / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, metadata in (
        ("pdf", {"CreationDate": None, "Producer": None, "Creator": None}),
        ("png", {"Software": None}),
    ):
        path = out / f"{stem}.{suffix}"
        figure.savefig(path, metadata=metadata)
        if suffix == "png":
            flatten(path)
        written.append(path)
    plt.close(figure)
    return written


def flatten(path: Path) -> None:
    """Drop the alpha channel: the PNG is opaque anyway, and RGB is asked for."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - matplotlib brings Pillow
        print(f"    (Pillow missing: {path.name} keeps its alpha channel)")
        return
    with Image.open(path) as image:
        if image.mode == "RGB":
            return
        dpi = image.info.get("dpi", (600, 600))
        white = Image.new("RGB", image.size, (255, 255, 255))
        white.paste(image, mask=image.split()[-1] if "A" in image.mode else None)
    white.save(path, dpi=dpi)


# ---------------------------------------------------------------------------
# Figure 1 - the scan, and where the control law starts to cost
# ---------------------------------------------------------------------------


def figure_1() -> tuple[list[Path], str]:
    table = worst(REFERENCE)
    figure, (left, right) = plt.subplots(1, 2, figsize=(TEXT, 72 * MM))

    have = sorted(table["B4"])
    edge = min(have)
    if edge > 30:
        left.axvspan(27.5, edge - 2.5, color=NOTHING, zorder=0, linewidth=0)
        left.text((27.5 + edge - 2.5) / 2, 0.97, "no\nsche-\ndule", ha="center",
                  va="top", fontsize=6.3, color=MUTED, linespacing=1.1)
    xs, ys = series(table["M0"])
    left.plot(xs, ys, color=MUTED, ls=(0, (4, 2)), lw=0.9, zorder=2,
              label=r"M0 line $1-\beta(1-s)$")
    if table.get("M1"):
        xs, ys = series(table["M1"])
        left.plot(xs, ys, ls="none", marker="o", mfc="none", mec=MUTED, ms=5.2,
                  mew=0.7, zorder=2, label="M1 (free gates)")
    for code in ORDER:
        xs, ys = series(table[code])
        left.plot(xs, ys, zorder=3, **STYLE[code])
    left.set_xlim(27.5, 102.5)
    left.set_ylim(0.5, 1.01)
    left.set_xticks(range(30, 101, 10))
    tidy(left, "allotted supply $s$ (% of nominal draw)", r"worst-off fraction $\min_i r_i$")
    figure.legend(*left.get_legend_handles_labels(), loc="outside lower center",
                  ncol=4, handlelength=2.4, columnspacing=1.4)
    tag(left, "a")

    for label in GAP_RUNS:
        points = gaps(label)
        xs, ys = series(points)
        right.plot(xs, ys, **RUN_STYLE[label])
    right.axhline(GAP_SHOWN, color=MUTED, ls=":", lw=0.8)
    right.text(101, GAP_SHOWN * 1.6, r"$\epsilon_{\mathrm{sat}}$", ha="right",
               va="bottom", fontsize=6.5, color=MUTED)
    right.set_yscale("log")
    right.set_xlim(27.5, 102.5)
    right.set_ylim(3e-9, 0.5)
    right.set_xticks(range(30, 101, 10))
    tidy(right, "allotted supply $s$ (% of nominal draw)",
         r"verified $U-L \geq \lambda(\mathrm{M0})-\lambda(\mathrm{B4})$")
    right.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), ncol=1, handlelength=2.6)
    tag(right, "b")

    m0_gap = gaps(REFERENCE)
    onset = max(p for p, g in m0_gap.items() if g > GAP_SHOWN)
    calm = max(g for p, g in m0_gap.items() if g <= GAP_SHOWN)
    caption = (
        "Scarcity scan on the Corning Canal. (a) Worst-off delivered fraction of the five "
        "alternatives as a function of the allotted supply, with the schedule-only line M0 "
        "and the free-gate level M1 at the points where it was computed; at the lowest "
        "supply no schedule exists. (b) Verified bound $U-L$ on "
        f"$\\lambda(\\mathrm{{M0}})-\\lambda(\\mathrm{{B4}})$ for "
        f"{NUMBER_WORDS[len(GAP_RUNS)]} of the {NUMBER_WORDS[runs_in_archive()]} runs, on a "
        "logarithmic scale; the dotted line marks $\\epsilon_{\\mathrm{sat}}=10^{-6}$. In "
        f"the reference run the bound remains below ${calm:.1e}$ down to "
        f"$s={onset + 5}\\%$, so that B4 attains the schedule-only level in this range; "
        f"from $s={onset}\\%$ downwards the bound measures the contribution of the "
        "control law"
    ).replace("e-0", "\\cdot10^{-").replace("$s=", "$s=")
    caption = re.sub(r"\$(\d\.\d)\\cdot10\^\{-(\d)\$", r"$\1\\cdot10^{-\2}$", caption)
    return save(figure, "fig1_scan"), caption


# ---------------------------------------------------------------------------
# Figure 2 - why the slope is beta and not the water balance
# ---------------------------------------------------------------------------


def figure_2() -> tuple[list[Path], str]:
    figure, (left, right) = plt.subplots(1, 2, figsize=(TEXT, 60 * MM), sharey=True)
    reference = profile(REFERENCE)
    minute = reference["minute"]
    share = reference["share"]
    cut = [m for m, s in zip(minute, share) if s > 0.0]
    start, end = cut[0], cut[-1] + 1

    for axis in (left, right):
        axis.fill_between(minute, 0.0, share, step=None, color=SHADE, lw=0,
                          label=r"cut in force $\sigma(t)$", zorder=1)
        axis.axvline(start, color=MUTED, ls=":", lw=0.7)
        axis.axvline(end, color=MUTED, ls=":", lw=0.7)
        axis.axhline(0.0, color="#a9a8a0", lw=0.5)
        axis.set_xlim(0, minute[-1] + 1)
        axis.set_xticks(range(0, int(minute[-1]) + 2, 30))
    left.step(minute, reference["held"], where="post", color="#2a78d6", ls="--",
              lw=1.0, label=r"block schedule $-w$", zorder=2)
    left.plot(minute, reference["delivered"], color=INK, lw=1.2,
              label=r"delivered $-(\Gamma w)(t)$", zorder=3)
    left.text(start + 2, -0.22, "cut begins,\nwindow opens", fontsize=6.3,
              color=MUTED, va="top")
    left.text(end + 2, -0.22, "last block\nends", fontsize=6.3, color=MUTED, va="top")
    tidy(left, "time (min)", r"reduction / (depth $\times$ nominal draw)")
    left.legend(loc="upper right", handlelength=2.2)
    tag(left, "a")

    betas = {}
    for label in FILTER_RUNS:
        data, slope = profile(label), line(label)
        betas[label] = slope["beta"]
        style = RUN_STYLE[label]
        right.plot(data["minute"], data["delivered"], color=style["color"], ls=style["ls"],
                   lw=1.1, label=f"{style['label']}: " + r"$\beta$" + f" = {slope['beta']:.4f}")
    water = line(REFERENCE)["water"]
    tidy(right, "time (min)")
    right.legend(loc="upper right", handlelength=2.6,
                 title=f"water balance {water:.4f}", title_fontsize=6.8)
    tag(right, "b")
    left.set_ylim(-0.6, 2.6)
    left.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])

    caption = (
        "Excess of the slope $\\beta$ over the water balance. (a) Solution of the slope "
        "programme for the reference filter (third order, cut-off $3\\cdot10^{-3}$ "
        "rad/s), in units of the restriction depth times the nominal draw: the share "
        "$\\sigma(t)$ of the cut in force (shaded), the optimal block reduction $-w$, and "
        "the reduction received by the users after the filter, $-(\\Gamma w)(t)$. The "
        "delivered reduction must cover $\\sigma(t)$ at every step of the cut and therefore "
        f"overshoots it; its mean over the window (from minute {int(start)}) is "
        f"$\\beta={betas[REFERENCE]:.4f}$, whereas the shaded area alone corresponds to the "
        f"water balance ${water:.4f}$. (b) Delivered reduction for two filters: the "
        f"slower cut-off $2\\cdot10^{{-3}}$ rad/s yields the larger slope, "
        f"$\\beta={betas['cut2e3']:.4f}$"
    )
    return save(figure, "fig2_source_ceiling"), caption


# ---------------------------------------------------------------------------
# Figure 3 - who goes short
# ---------------------------------------------------------------------------


def figure_3() -> tuple[list[Path], str]:
    table = shares(REFERENCE, SHOWN)
    level = worst(REFERENCE)["M0"][SHOWN]
    users = sorted(table["B4"])
    figure, axis = plt.subplots(figsize=(TEXT, 58 * MM))
    offsets = {code: (index - 2) * 0.13 for index, code in enumerate(ORDER)}
    for code in ORDER:
        style = dict(STYLE[code])
        style.pop("ls")
        axis.plot([u + offsets[code] for u in users], [table[code][u] for u in users],
                  ls="none", ms=4.0, **style)
    axis.axhline(level, color=MUTED, ls=(0, (4, 2)), lw=0.9)
    axis.text(users[-1] + 0.45, level + 0.006, r"$\lambda(\mathrm{M0})$", ha="right",
              va="bottom", fontsize=6.8, color=MUTED)
    axis.set_xticks(users)
    axis.set_xticklabels([str(u) for u in users])
    axis.set_xlim(users[0] - 0.6, users[-1] + 0.6)
    axis.set_ylim(0.45, 1.03)
    tidy(axis, "user (pool number, counted from the head of the canal)",
         r"delivered fraction $r_i$ at $s=" + str(SHOWN) + r"\%$")
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncol=5,
                  handletextpad=0.3, columnspacing=1.4)

    lowest = {code: min(table[code].values()) for code in ORDER}
    caption = (
        f"Delivered fraction of every user at $s={SHOWN}\\%$ under the five alternatives. "
        "The dashed line marks the schedule-only level "
        f"$\\lambda(\\mathrm{{M0}})={level:.4f}$, above which no schedule can raise the "
        "worst-off fraction; the users are numbered from the head of the canal. The lowest "
        f"fraction is {lowest['B4']:.4f} under B4, compared with "
        f"{lowest['B5']:.4f} (B5), {lowest['B1']:.4f} (B1), {lowest['B2']:.4f} (B2) and "
        f"{lowest['B3']:.4f} (B3)"
    )
    return save(figure, "fig3_who_goes_short"), caption


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3}


def write_captions(captions: dict[int, str]) -> Path:
    out = repo_root() / "results" / "figures"
    lines = [
        "# Figure captions",
        "",
        "Generated by `scripts/make_figures.py`, with every number read from the "
        "same tables as the figure. The manuscript carries these captions in its text.",
        "",
    ]
    for number in sorted(captions):
        lines += [f"**Figure {number}.** {captions[number]}.", ""]
    path = out / "captions.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, nargs="+", choices=sorted(FIGURES))
    args = parser.parse_args(argv)
    house_style()
    captions = {}
    for number in args.only or sorted(FIGURES):
        paths, captions[number] = FIGURES[number]()
        for path in paths:
            print(f"  fig {number}  {path.relative_to(repo_root())}", flush=True)
    if not args.only:
        print(f"  captions  {write_captions(captions).relative_to(repo_root())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Publication-quality figures from the experiment JSON.

    python scripts/make_figures.py                      # latest run of each kind
    python scripts/make_figures.py --main runs/X/results.json \
                                  --robustness runs/robustness-Y/results.json

Writes PDF (vector, for LaTeX) and PNG (for viewing) into ``figures/``.

Design notes
------------
Colors are a validated three-hue categorical palette (blue / orange / aqua);
all three clear the colorblind-separation and normal-vision floors on an
all-pairs basis. **Hue follows the architecture, fixed across every figure**, so
"Equivariant is aqua" holds everywhere -- a reader never has to re-learn the
mapping.

Identity is never carried by color alone. Where the category axis names each
mark (Figures 1, 5) the axis *is* the legend. Where color distinguishes series
within a group (Figure 3) a legend is drawn. On line charts (Figures 2, 4) each
series is labeled directly at its right endpoint, which also supplies the
visible-label relief that the two lower-contrast hues require.

One axis per plot, no dual scales. Gridlines and axes are solid hairlines a
single shade off the surface; dashing is reserved for the two reference levels
(doing nothing, and the best enumerated candidate), where it genuinely means
"threshold".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import tempfile

# Must precede the matplotlib import; the default ~/.matplotlib may be unwritable.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

# --------------------------------------------------------------------------- #
# Validated palette and chrome (see references/palette.md)
# --------------------------------------------------------------------------- #
SERIES = {"mlp": "#257de0", "mlp_aug": "#f47230", "equivariant": "#00b894"}
LABELS = {"mlp": "MLP", "mlp_aug": "MLP + aug", "equivariant": "Equivariant"}
ORDER = ("mlp", "mlp_aug", "equivariant")

SURFACE = "#ffffff"
INK = "#191919"      # primary text
INK_2 = "#666666"    # axis ticks, subtitles, annotations
GRID = "#e7e7e7"     # hairline gridline
AXIS = "#c2c2c2"     # baseline / axis rule

LINE_W = 1.8
MARKER = 6.0


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "figure.facecolor": SURFACE,
            "figure.dpi": 150,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.titlecolor": INK,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.6,
            "legend.borderaxespad": 0,
            "legend.labelcolor": INK,
        }
    )


def despine(ax, keep=("left", "bottom")) -> None:
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """Left-aligned title with an optional subtitle beneath it, never overlapping."""
    ax.set_title(title, pad=20 if subtitle else 9)
    if subtitle:
        ax.text(
            0, 1.035, subtitle, transform=ax.transAxes,
            color=INK_2, fontsize=8, va="bottom", ha="left",
        )


def grid_only(ax, axis: str) -> None:
    """Hairline grid on one axis; none on the other."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.grid(False, axis="x" if axis == "y" else "y")


def m(v) -> float:
    """Mean of a ``[mean, std]`` pair, or of a legacy single-run metrics dict."""
    if isinstance(v, dict):
        return float(v["normalized_score"])
    return float(v[0])


def s(v) -> float:
    """Std of a ``[mean, std]`` pair; a legacy dict carries no spread."""
    if isinstance(v, dict):
        return 0.0
    return float(v[1])


def sci(v: float) -> str:
    """Render a magnitude as a typeset power of ten, e.g. 1.8x10^-8."""
    exp = int(math.floor(math.log10(v)))
    return f"{v / 10 ** exp:.1f}$\\times$10$^{{{exp}}}$"


def save(fig, out_dir: pathlib.Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {out_dir / name}.pdf  +  .png")


# --------------------------------------------------------------------------- #
# Figure 1 -- headline: quality and symmetry side by side
# --------------------------------------------------------------------------- #
def fig_quality_and_symmetry(main: dict, out_dir: pathlib.Path) -> None:
    qs = main["quality_and_symmetry"]
    kinds = [k for k in ORDER if k in qs]
    y = range(len(kinds))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.4), sharey=True, gridspec_kw={"wspace": 0.08}
    )

    # (a) normalized score -- horizontal bars, value labelled at the end.
    scores = [m(qs[k]["normalized_score"]) for k in kinds]
    errs = [s(qs[k]["normalized_score"]) for k in kinds]
    ax1.barh(
        list(y), scores, height=0.42,
        color=[SERIES[k] for k in kinds],
        xerr=errs if any(errs) else None,
        error_kw={"ecolor": INK_2, "elinewidth": 0.9, "capsize": 2.5},
    )
    ax1.axvline(1.0, color=INK_2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax1.text(
        1.0, -0.72, "best enumerated", color=INK_2, fontsize=7.5,
        va="bottom", ha="center",
    )
    # Clear the error-bar cap before placing the value.
    for i, (v, e) in enumerate(zip(scores, errs)):
        ax1.text(v + e + 0.05, i, f"{v:.3f}", color=INK, fontsize=8.5, va="center", ha="left")

    ax1.set_yticks(list(y), [LABELS[k] for k in kinds])
    ax1.set_xlim(0, 1.30)
    ax1.set_ylim(len(kinds) - 0.5, -0.9)
    ax1.set_xlabel("normalized welfare score")
    titled(ax1, "a   Mechanism quality")
    grid_only(ax1, "x")
    despine(ax1)

    # (b) symmetry error -- dot plot on a log axis. Bars would imply
    # proportional length, which is meaningless across seven decades.
    sym = [max(m(qs[k]["symmetry_error_mean"]), 1e-10) for k in kinds]
    for i, (k, v) in enumerate(zip(kinds, sym)):
        ax2.plot([1e-10, v], [i, i], color=GRID, lw=1.4, zorder=1, solid_capstyle="round")
        ax2.plot(
            v, i, "o", color=SERIES[k], markersize=MARKER,
            markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=3,
        )
        ax2.text(v * 2.4, i, sci(v), color=INK, fontsize=8.5, va="center")

    ax2.set_xscale("log")
    ax2.set_xlim(1e-10, 1e3)
    ax2.set_xlabel("mean $|f(g\\cdot U) - g\\cdot f(U)|$   (log scale)")
    titled(ax2, "b   Symmetry consistency")
    ax2.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    grid_only(ax2, "x")
    despine(ax2, keep=("bottom",))

    save(fig, out_dir, "fig1_quality_and_symmetry")


# --------------------------------------------------------------------------- #
# Figure 2 -- sample efficiency
# --------------------------------------------------------------------------- #
def fig_sample_efficiency(main: dict, out_dir: pathlib.Path) -> None:
    sweep = main.get("sample_efficiency") or {}
    if not sweep:
        print("  (skipped fig2: no sample_efficiency in results -- run without --skip-sweep)")
        return

    present = [k for k in ORDER if k in sweep]
    sizes = sorted(int(n) for n in sweep[present[0]])

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k in present:
        mu = [m(sweep[k][str(n)]) for n in sizes]
        sd = [s(sweep[k][str(n)]) for n in sizes]

        if any(sd):
            ax.fill_between(
                sizes, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)],
                color=SERIES[k], alpha=0.13, linewidth=0,
            )
        ax.plot(
            sizes, mu, "-o", color=SERIES[k], lw=LINE_W, markersize=MARKER,
            markeredgecolor=SURFACE, markeredgewidth=1.3, clip_on=False, zorder=3,
        )
        # Direct endpoint label: identity without a legend box.
        ax.annotate(
            LABELS[k], (sizes[-1], mu[-1]), textcoords="offset points", xytext=(9, 0),
            color=SERIES[k], fontsize=8.5, va="center", fontweight="medium",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set_xlabel("training games")
    ax.set_ylabel("normalized welfare score")
    titled(ax, "Sample efficiency", "gradient steps held constant across sizes")
    ax.set_xlim(min(sizes) * 0.92, max(sizes) * 1.08)
    grid_only(ax, "y")
    despine(ax)
    fig.subplots_adjust(right=0.78)
    save(fig, out_dir, "fig2_sample_efficiency")


# --------------------------------------------------------------------------- #
# Figure 3 -- generalization to held-out payoff distributions
# --------------------------------------------------------------------------- #
PRETTY_DIST = {
    "normal": "normal\n(in-dist.)",
    "uniform": "uniform",
    "common_interest": "common\ninterest",
    "zero_sum": "zero-sum",
}


def fig_generalization(main: dict, out_dir: pathlib.Path) -> None:
    gen = main.get("generalization") or {}
    if not gen:
        print("  (skipped fig3: no generalization block)")
        return

    # zero_sum has identically zero welfare, so no mechanism can score on it.
    dists = [d for d in ("normal", "uniform", "common_interest") if d in next(iter(gen.values()))]
    kinds = [k for k in ORDER if k in gen]
    width = 0.26

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for j, k in enumerate(kinds):
        xs = [i + (j - (len(kinds) - 1) / 2) * width for i in range(len(dists))]
        mu = [m(gen[k][d]) for d in dists]
        sd = [s(gen[k][d]) for d in dists]
        ax.bar(
            xs, mu, width=width - 0.025,  # 2px surface gap between adjacent bars
            color=SERIES[k], label=LABELS[k],
            yerr=sd if any(sd) else None,
            error_kw={"ecolor": INK_2, "elinewidth": 0.9, "capsize": 2},
        )

    ax.axhline(0, color=AXIS, lw=0.9, zorder=2)
    ax.set_xticks(range(len(dists)), [PRETTY_DIST[d] for d in dists])
    ax.set_ylabel("normalized welfare score")
    titled(
        ax, "Generalization to held-out payoff distributions",
        "trained on 'normal' only;  0 = no better than not intervening",
    )
    # Below the plot: the bars reach the top of the axes, and anything above it
    # would land on the title block.
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3,
        columnspacing=1.8, handlelength=1.0,
    )
    grid_only(ax, "y")
    despine(ax)
    save(fig, out_dir, "fig3_generalization")


# --------------------------------------------------------------------------- #
# Figure 4 -- behavioral misspecification
# --------------------------------------------------------------------------- #
def fig_lambda(rob: dict, out_dir: pathlib.Path) -> None:
    lam_block = (rob or {}).get("lambda_robustness") or {}
    if not lam_block:
        print("  (skipped fig4: no lambda_robustness block)")
        return

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    trained_at = 2.0
    present = [k for k in ORDER if k in lam_block]
    lams = sorted(float(l) for l in lam_block[present[0]])

    for k in present:
        mu = [m(lam_block[k][_key(lam_block[k], l)]) for l in lams]
        sd = [s(lam_block[k][_key(lam_block[k], l)]) for l in lams]

        if any(sd):
            ax.fill_between(
                lams, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)],
                color=SERIES[k], alpha=0.13, linewidth=0,
            )
        ax.plot(
            lams, mu, "-o", color=SERIES[k], lw=LINE_W, markersize=MARKER,
            markeredgecolor=SURFACE, markeredgewidth=1.3, clip_on=False, zorder=3,
        )
        ax.annotate(
            LABELS[k], (lams[-1], mu[-1]), textcoords="offset points", xytext=(9, 0),
            color=SERIES[k], fontsize=8.5, va="center", fontweight="medium",
        )

    ax.axhline(0, color=AXIS, lw=0.9, zorder=2)
    ax.axvline(trained_at, color=INK_2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        "trained here", (trained_at, ax.get_ylim()[0]), textcoords="offset points",
        xytext=(5, 8), color=INK_2, fontsize=7.5,
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(lams, [f"{l:g}" for l in lams])
    ax.set_xlabel("agent rationality $\\lambda$ at evaluation")
    ax.set_ylabel("normalized welfare score")
    titled(
        ax, "Behavioral misspecification",
        "mechanism frozen;  baseline recomputed at each $\\lambda$",
    )
    grid_only(ax, "y")
    despine(ax)
    fig.subplots_adjust(right=0.78)
    save(fig, out_dir, "fig4_misspecification")


def _key(d: dict, value: float) -> str:
    """Recover the JSON string key for a float lambda."""
    for k in d:
        if float(k) == value:
            return k
    raise KeyError(value)


# --------------------------------------------------------------------------- #
# Figure 5 -- group truncation: a sample of a group is not a subgroup
# --------------------------------------------------------------------------- #
def fig_group_truncation(rob: dict, out_dir: pathlib.Path) -> None:
    gt = (rob or {}).get("group_truncation") or {}
    if not gt:
        print("  (skipped fig5: no group_truncation block)")
        return

    rows = []
    for key, v in gt.items():
        if "symmetry_full" not in v:  # older schema, or a non-averaging reference
            continue
        size = v.get("group_size", 0)
        if key in ("mlp", "mlp_aug"):
            label, order = LABELS[key], 0 if key == "mlp" else 1
        elif key == "equivariant_cyclic_subgroup":
            label, order = f"cyclic subgroup ({size})", 3
        elif size <= 1:
            # Averaging over the identity alone is simply no averaging.
            label, order = "no averaging (1)", 2
        else:
            label = f"full group ({size})" if v.get("is_subgroup") else f"strided subset ({size})"
            order = 4 if v.get("is_subgroup") else 2
        rows.append((order, size, label, v))
    if not rows:
        print("  (skipped fig5: results predate the subgroup arm)")
        return
    rows.sort(key=lambda r: (r[0], r[1]))

    labels = [r[2] for r in rows]
    y = list(range(len(rows)))

    fig, ax = plt.subplots(figsize=(5.8, 0.44 * len(rows) + 1.6))
    for i, (_, _, _, v) in enumerate(rows):
        full = max(m(v["symmetry_full"]), 1e-10)
        sub = max(m(v["symmetry_subgroup"]), 1e-10)
        ax.plot([min(full, sub), max(full, sub)], [i, i], color=GRID, lw=1.4, zorder=1)
        # Marker SHAPE carries which group the error is measured against, so the
        # architecture hues stay free to mean what they mean elsewhere. The hollow
        # diamond is drawn larger and first, so a coincident pair reads as a dot
        # nested inside a diamond rather than one marker hiding the other.
        ax.plot(sub, i, "D", color=SURFACE, markersize=MARKER + 3.4,
                markeredgecolor=SERIES["mlp"], markeredgewidth=1.6, zorder=2)
        ax.plot(full, i, "o", color=SERIES["mlp"], markersize=MARKER - 1.0,
                markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(1e-10, 1e1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("mean equivariance error   (log scale)")
    titled(ax, "A sample of a group is not a subgroup",
           "$A=4$;  the full group has 576 elements")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="none", color=SERIES["mlp"], markersize=MARKER - 1.0,
                   markeredgecolor=SURFACE, markeredgewidth=1.0, label="vs. full group"),
            Line2D([], [], marker="D", ls="none", color=SURFACE, markersize=MARKER + 2.0,
                   markeredgecolor=SERIES["mlp"], markeredgewidth=1.6, label="vs. cyclic subgroup"),
        ],
        loc="lower right",
    )
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.xaxis.set_minor_formatter(NullFormatter())
    grid_only(ax, "x")
    despine(ax)
    save(fig, out_dir, "fig5_group_truncation")


# --------------------------------------------------------------------------- #
def latest(runs: pathlib.Path, prefix: str) -> pathlib.Path | None:
    if not runs.is_dir():
        return None
    cands = sorted(
        (d for d in runs.iterdir() if d.is_dir() and d.name.startswith(prefix)
         and (d / "results.json").is_file()),
        key=lambda d: d.name,
    )
    return cands[-1] / "results.json" if cands else None


def main_cli() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", type=str, help="results.json from run_experiment.py")
    p.add_argument("--robustness", type=str, help="results.json from run_robustness.py")
    p.add_argument("--runs", type=str, default=str(root / "runs"))
    p.add_argument("--out", type=str, default=str(root / "figures"))
    args = p.parse_args()

    runs = pathlib.Path(args.runs)
    main_path = pathlib.Path(args.main) if args.main else latest(runs, "20")
    rob_path = pathlib.Path(args.robustness) if args.robustness else latest(runs, "robustness-")

    if main_path is None and rob_path is None:
        sys.exit(f"no results.json found under {runs} -- run an experiment first")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    print(f"main:       {main_path}")
    print(f"robustness: {rob_path}")
    print(f"out:        {out_dir}\n")

    if main_path is not None:
        main = json.loads(main_path.read_text())
        fig_quality_and_symmetry(main, out_dir)
        fig_sample_efficiency(main, out_dir)
        fig_generalization(main, out_dir)
    if rob_path is not None:
        rob = json.loads(rob_path.read_text())
        fig_lambda(rob, out_dir)
        fig_group_truncation(rob, out_dir)

    print("\ndone")


if __name__ == "__main__":
    main_cli()

"""Optional S11 companion figure, using the exact validated convergence records."""

import gzip
import json
from collections import defaultdict
from math import inf
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from report import PAIRS, RESULTS, references

COLORS = {
    "node": "#c24b20",
    "both": "#126baf",
    "oracle": "#07806d",
    "full": "#28243c",
    "none": "#28243c",
}


def curve(records, limit, reference):
    """Treat unavailable plans as infinity at each time, including failed seeds."""
    best = [inf] * len(records)
    events = sorted(
        (e["elapsed_s"], i, e["cost"])
        for i, record in enumerate(records)
        for e in record["events"]
        if e["cost"] is not None and 0 <= e["elapsed_s"] <= limit
    )
    points = []
    for t, i, cost in events:
        best[i] = min(best[i], cost)
        ratio = median(best) / reference
        if ratio < inf and (not points or ratio < points[-1][1]):
            points.append((t, ratio))
    if points:
        points.append((limit, points[-1][1]))
    return points


def main():
    grouped = defaultdict(list)
    with gzip.open(RESULTS / "convergence.jsonl.gz", "rt") as stream:
        for record in map(json.loads, stream):
            grouped[record["solver"], record["pair"], record["variant"]].append(record)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7), sharey="row")
    refs = references()
    names = {
        "both": "Node + resharding",
        "oracle": "Oracle",
        "node": "Node match",
        "none": "No Crosscuts",
        "full": "Full",
    }
    for row, solver in enumerate(("xla", "iopddl")):
        xla = solver == "xla"
        for col, pair in enumerate(PAIRS):
            ax = axes[row, col]
            limit = 600 if xla else (120 if pair == "IR" else 60)
            target = 5 if xla else 1.05
            ax.axhline(target, color="#727584", ls=":", lw=1.2)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e6e7ed", lw=0.65)
            absent = []
            for name in ("full" if xla else "none", "node", "both", "oracle"):
                runs = grouped[solver, pair, name]
                if len(runs) != 10:
                    raise ValueError(f"Incomplete runs for {solver} {pair} {name}")
                points = curve(runs, limit, refs[pair][1])
                if points:
                    ax.step(*zip(*points), where="post", color=COLORS[name], lw=1.7)
                else:
                    absent.append(name)
            if absent:
                ax.text(
                    0.96,
                    0.93,
                    ", ".join(names[v] for v in absent) + " · no median",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    color="#525469",
                )
            if xla:
                ax.set_title("/".join(pair), weight="bold", pad=10)
                ax.set_yscale("log")
                ax.set_ylim(0.9, 300)
                ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 30, 100, 300]))
                ax.minorticks_off()
                ax.set_xticks([0, 150, 300, 450, 600])
                ax.axvline(300, color="#cccdd5", lw=0.9, ls="--", zorder=0)
            else:
                ax.set_ylim(0.96, 1.57)
                ax.set_xticks([0, limit / 4, limit / 2, 3 * limit / 4, limit])
                ax.set_yticks([1, 1.05, 1.2, 1.35, 1.5])
            ax.set_xlim(0, limit)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#aeb0bf")
            ax.tick_params(labelsize=8, length=2, pad=4)
            if col == 0:
                ax.set_ylabel("Native XLA  ·  log scale" if xla else "IOPDDL", fontsize=10)
    fig.subplots_adjust(left=0.065, bottom=0.16, right=0.985, top=0.80, wspace=0.16, hspace=0.23)
    fig.text(
        0.065, 0.938, "Median cost relative to the unrestricted reference", weight="bold", size=16
    )
    labels = {
        "full": "Full Crosscuts (XLA) / no Crosscuts (IOPDDL)",
        "node": "Node match",
        "both": "Node + resharding",
        "oracle": "Oracle grouping",
    }
    legend = [Line2D([], [], lw=2.2, color=COLORS[v], label=l) for v, l in labels.items()]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.058, 0.906),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(0.52, 0.085, "Elapsed seconds including setup", ha="center", size=10)
    fig.text(
        0.065,
        0.03,
        "Ten seeds per curve. Lines begin with six valid plans. Dotted lines mark the 5× and 1.05× targets. Dashed lines mark 300 seconds.",
        size=9,
    )
    fig.savefig(RESULTS / "convergence.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()

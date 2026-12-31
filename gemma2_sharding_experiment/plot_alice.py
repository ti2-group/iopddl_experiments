#!/usr/bin/env python3
"""Plot paired solver objective and measured GPU time swarms from Gemma trials."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

WORKLOADS = {
    "sft": "SFT",
    "inference-short": "Short · 512 tokens",
    "inference-medium": "Medium · 2,048 tokens",
    "inference-long": "Long · 8,160 tokens",
}
CHECKPOINTS = (300, 600, 900, 1800, 3600)
PANEL_KEYS = [(4, w) for w in WORKLOADS if w != "inference-long"] + [
    (8, w) for w in WORKLOADS
]
POSITIONS = [("iopddl", 300), *(("cp_sat", t) for t in CHECKPOINTS)]
LABELS = ["IOPDDL\n5 min", *[f"CP-SAT\n{t // 60} min" for t in CHECKPOINTS]]
COLORS = {"iopddl": "#126baf", "cp_sat": "#c24b20"}
SEEDS = dict(enumerate(("o", "s", "^", "D", "v", "P", "X", "<", ">", "h"), 1))


def read_csv(path):
    required = {"mesh", "workload", "solver", "seed", "checkpoint",
                "objective_ns", "measured_ns", "status"}
    groups = defaultdict(list)
    keys = set()
    with path.open(newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), start=2):
            missing = required - row.keys()
            if missing:
                raise ValueError(f"{path} lacks columns {sorted(missing)}")
            if row["checkpoint"] == "returned":
                continue
            mesh, workload = int(row["mesh"]), row["workload"]
            solver, checkpoint = row["solver"], int(row["checkpoint"])
            seed = int(row["seed"])
            key = (mesh, workload, solver, checkpoint, seed)
            if (mesh, workload) not in PANEL_KEYS or (solver, checkpoint) not in POSITIONS:
                raise ValueError(f"Unknown campaign case on row {index}: {key}")
            if key in keys or seed not in SEEDS:
                raise ValueError(f"Duplicate row or invalid seed on row {index}: {key}")
            keys.add(key)
            objective = float(row["objective_ns"]) / 1e9 if row["objective_ns"] else None
            measured = float(row["measured_ns"]) / 1e9 if row["measured_ns"] else None
            if (objective is not None and (not math.isfinite(objective) or objective <= 0)
                    or measured is not None and (not math.isfinite(measured) or measured <= 0)):
                raise ValueError(f"Invalid time or objective on row {index}")
            if (row["status"] == "ok") != (measured is not None):
                raise ValueError(f"Expected measured time exactly when status is ok on row {index}")
            fraction = float(row.get("bfc_fraction") or .90)
            groups[key[:-1]].append((seed, objective, measured, fraction))
    if not keys:
        raise ValueError(f"{path} has no requested checkpoints")
    return groups


def seed_positions(seeds):
    """Fixed lanes preserve the solver/seed pairing even when rankings change."""
    pitch = min(.15, .78 / max(1, len(seeds) - 1))
    return {seed: (index - (len(seeds) - 1) / 2) * pitch for index, seed in enumerate(seeds)}


def plot(groups, output_dir):
    """Align the two metrics vertically and share each workload's scale across meshes."""
    seeds = sorted({p[0] for group in groups.values() for p in group})
    alternate = any(p[2] is not None and p[3] != .90
                    for group in groups.values() for p in group)
    fig = plt.figure(figsize=(18, 13.6), dpi=144, facecolor="white")
    ink = "#18283e"
    grey = "#536276"
    fig.text(.10, .956, "Gemma 2 27B   /   V100 sharding", fontsize=22, color=ink,
             weight="bold", va="center")
    fig.text(.10, .923, f"{len(seeds)} seeds per solver   ·   Read straight down for the same solver, checkpoint and seed"
             "   ·   Times in seconds", fontsize=11, color=grey)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS[solver], label=label, markersize=7)
        for solver, label in (("iopddl", "IOPDDL"), ("cp_sat", "CP-SAT"))
    ]
    handles.append(Line2D([], [], color=ink, label="Median", lw=1.5))
    if alternate:
        handles.append(Line2D([], [], linestyle="", marker="o", markerfacecolor="none",
                              color=ink, label="Alternate preallocation"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .97),
               ncol=len(handles), frameon=False, fontsize=10)
    offsets = seed_positions(seeds)
    size = 29 if len(seeds) <= 5 else 12
    pairs = []
    for mesh, top in [(4, .845), (8, .426)]:
        fig.text(.10, top+.033, f"{mesh} V100 GPUs", color=ink, weight="bold", fontsize=14)
        fig.text(.205, top+.033, "Single host" if mesh == 4 else "Two hosts, four GPUs each",
                 color=grey, fontsize=10)
        for col, (workload, title) in enumerate(WORKLOADS.items()):
            if (mesh, workload) not in PANEL_KEYS:
                continue
            left = .10 + col*.224
            fig.text(left, top+.006, title, size=11, color=ink, weight="bold")
            comparison = [p[f] for count in (4, 8) for solver, cut in POSITIONS
                          for p in groups[count, workload, solver, cut]
                          for f in (1, 2) if p[f] is not None]
            for field, label in [(1, "Solver\nobjective"), (2, "Measured\nGPU time")]:
                bottom = top - .156 - (field-1)*.163
                ax = fig.add_axes([left, bottom, .199, .146])
                if field == 1:
                    objective_axis = ax
                ax.set_xlim(-.52, len(POSITIONS)-.48)
                ax.set_xticks(range(len(LABELS)), LABELS)
                ax.tick_params(labelbottom=field == 2, labelsize=8, length=0, pad=5, colors=grey)
                ax.set_facecolor("#f8fafc" if field == 1 else "#ffffff")
                ax.grid(axis="y", color="#dce3ec", lw=.65)
                ax.set_axisbelow(True)
                ax.spines[["top", "left", "right"]].set_visible(False)
                ax.spines["bottom"].set_color("#bcc8d6")
                for loc in range(len(POSITIONS)):
                    if loc < len(POSITIONS)-1:
                        ax.axvline(loc+.5, color="#c0ccdb" if not loc else "#e1e6ee", lw=.65)
                    # Keep an empty lane when the corresponding GPU timing is missing.
                    for offset in offsets.values():
                        ax.axvline(loc+offset, color="#a6b6c9", alpha=.17, lw=.42, zorder=0)
                if col == 0:
                    fig.text(.023, bottom+.068, label, size=11, color=ink, va="center",
                             weight="bold", linespacing=1.35)
                if not comparison:
                    ax.set_yticks([])
                    continue
                low, high = min(comparison), max(comparison)
                if high/low > 4:
                    ax.set_yscale("log")
                    lo, hi = low/1.26, high*1.25
                    ax.set_ylim(lo, hi)
                    ticks = [v*10**e for e in range(-4, 6) for v in (1, 2, 5)]
                    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
                    ax.yaxis.set_minor_locator(NullLocator())
                    if field == 1:
                        fig.text(left+.197, top+.006, "Log scale", fontsize=8, ha="right", color=grey)
                else:
                    pad = max((high-low)*.16, high*.035)
                    ax.set_ylim(max(0, low-pad), high+pad)
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                for loc, (solver, cut) in enumerate(POSITIONS):
                    data = groups[mesh, workload, solver, cut]
                    if field == 2:
                        for seed, objective, runtime, fraction in sorted(data):
                            # Convert both data coordinates through the exact transforms used in the PNG.
                            x = loc + offsets[seed]
                            def coord(axis, value):
                                return fig.transFigure.inverted().transform(axis.transData.transform((x, value)))
                            xx = coord(ax, low)[0] * 1800
                            y1 = None if objective is None else (1-coord(objective_axis, objective)[1])*1360
                            y2 = None if runtime is None else (1-coord(ax, runtime)[1])*1360
                            width = .199*1800/6.04*min(.15, .78/max(1, len(seeds)-1))
                            method = "IOPDDL" if solver == "iopddl" else "CP-SAT"
                            label_text = f"{mesh} GPUs · {title} · {method} {cut//60} min · seed {seed}"
                            pairs.append([label_text, xx, y1, y2, (1-top+.01)*1360, (1-bottom)*1360,
                                          width, objective, runtime, fraction])
                    points = [(p[0], p[field]) for p in data if p[field] is not None]
                    if not points:
                        ax.text(loc, .04, "—", color=grey, ha="center",
                                transform=ax.get_xaxis_transform())
                        continue
                    if len(points) < len(seeds):
                        ax.text(loc, .018, f"n={len(points)}", color="#734924", ha="center",
                                va="bottom", fontsize=7, transform=ax.get_xaxis_transform())
                    mid = median(v for _, v in points)
                    ax.plot([loc-.41, loc+.41], [mid]*2, lw=1.35, color=ink, zorder=2)
                    for seed, value in points:
                        x = loc + offsets[seed]
                        ax.scatter(x, value, marker=SEEDS[seed], s=size, color=COLORS[solver],
                                   edgecolor="white", linewidth=.3, zorder=3)
                        if field == 2 and any(p[0] == seed and p[3] != .90 for p in data):
                            ax.scatter(x, value, marker="o", s=size*3.1, facecolors="none",
                                       edgecolor=ink, linewidth=1, zorder=4)
        if mesh == 4:
            fig.text(.775, top-.026, "Reading the swarms", weight="bold", color=ink, size=12)
            fig.text(.775, top-.05, "Every solver and budget has a column.\n"
                     "Within it, seeds run left to right in the\n"
                     "same order above and below.\n\n"
                     "The top row shows the objective with\n"
                     "the graph constant removed.\n"
                     "Below is the median of five GPU timings.\n\n"
                     "Each workload uses one seconds scale.\n"
                     "An empty lane means no measurement.\n"
                     "The long prompt runs on eight GPUs only.",
                     va="top", fontsize=10, color=grey, linespacing=1.42)
    handles = [Line2D([], [], linestyle="", marker=SEEDS[k], color=grey, label=f"Seed {k}",
                      markersize=6) for k in seeds]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.095, .01),
               ncol=len(seeds), frameon=False, fontsize=9, columnspacing=1.6)
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"alice-swarm.{extension}", dpi=200)
    from paired_view import write_view
    write_view(output_dir / "alice-swarm", pairs)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    plot(read_csv(args.csv), args.out_dir)


if __name__ == "__main__":
    main()

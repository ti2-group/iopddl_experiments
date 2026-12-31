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


def swarm_positions(ax, center, points, diameter=10):
    """Use display coordinates to keep nearby points legible, including exact ties."""
    transform = ax.transData
    placed = []
    for seed, value in sorted(points, key=lambda p: (p[1], p[0])):
        x, y = transform.transform((center, value))
        candidates = [0.0]
        for offset, other_y in placed:
            dy = y - other_y
            if abs(dy) < diameter:
                dx = math.sqrt(diameter * diameter - dy * dy) + 0.1
                candidates += [offset - dx, offset + dx]
        offset = min(
            (dx for dx in candidates if all(math.hypot(dx - ox, y - oy) >= diameter
                                             for ox, oy in placed)),
            key=lambda dx: (abs(dx), dx),
        )
        placed.append((offset, y))
        yield seed, transform.inverted().transform((x + offset, y))[0], value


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
    fig.text(.10, .923, f"{len(seeds)} seeds per solver   ·   Each point is one seed at a search budget"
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
    diameter = 11 if len(seeds) <= 5 else 6.7
    size = 29 if len(seeds) <= 5 else 11
    for mesh, top in [(4, .845), (8, .426)]:
        fig.text(.10, top+.033, f"{mesh} V100 GPUs", color=ink, weight="bold", fontsize=14)
        fig.text(.205, top+.033, "Single host" if mesh == 4 else "Two hosts, four GPUs each",
                 color=grey, fontsize=10)
        ncols = 3 if mesh == 4 else 4
        for col, (workload, title) in enumerate(WORKLOADS.items()):
            if (mesh, workload) not in PANEL_KEYS:
                continue
            left = .10 + col*.224
            fig.text(left, top+.006, title, size=11, color=ink, weight="bold")
            comparison = [p[f] for count in (4, 8) for solver, cut in POSITIONS
                          for p in groups[count, workload, solver, cut]
                          for f in (1, 2) if p[f] is not None]
            for field, label in [(1, "Solver\nobjective"), (2, "Measured\nGPU time")]:
                bottom = top - .147 - (field-1)*.172
                ax = fig.add_axes([left, bottom, .199, .137])
                ax.set_xlim(-.52, len(POSITIONS)-.48)
                ax.set_xticks(range(len(LABELS)), LABELS)
                ax.tick_params(labelbottom=field == 2, labelsize=8, length=0, pad=5, colors=grey)
                ax.set_facecolor("#f8fafc" if field == 1 else "#ffffff")
                ax.grid(axis="y", color="#dce3ec", lw=.65)
                ax.set_axisbelow(True)
                ax.spines[["top", "left", "right"]].set_visible(False)
                ax.spines["bottom"].set_color("#bcc8d6")
                ax.axvline(.5, color="#ccd5df", lw=.9)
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
                    for seed, x, value in swarm_positions(ax, loc, points, diameter):
                        ax.scatter(x, value, marker=SEEDS[seed], s=size, color=COLORS[solver],
                                   edgecolor="white", linewidth=.3, zorder=3)
                        if field == 2 and any(p[0] == seed and p[3] != .90 for p in data):
                            ax.scatter(x, value, marker="o", s=size*3.1, facecolors="none",
                                       edgecolor=ink, linewidth=1, zorder=4)
        if ncols == 3:
            fig.text(.775, top-.026, "Reading the swarms", weight="bold", color=ink, size=12)
            fig.text(.775, top-.05, "The upper row shows the solver score\n"
                     "with the graph constant removed.\n"
                     "The lower row shows the median of\n"
                     "five synchronized GPU measurements.\n\n"
                     "Both rows use the same scale for each\n"
                     "workload across the two meshes.\n"
                     "Missing timings are omitted. Counts\n"
                     "mark groups with fewer observations.\n\n"
                     "The long prompt runs on eight GPUs only.",
                     va="top", fontsize=10, color=grey, linespacing=1.42)
    handles = [Line2D([], [], linestyle="", marker=SEEDS[k], color=grey, label=f"Seed {k}",
                      markersize=6) for k in seeds]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.095, .01),
               ncol=len(seeds), frameon=False, fontsize=9, columnspacing=1.6)
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"alice-swarm.{extension}", dpi=200)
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

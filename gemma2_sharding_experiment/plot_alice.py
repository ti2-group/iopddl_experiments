#!/usr/bin/env python3
"""Plot the three-seed Gemma pilot from the campaign CSV."""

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
SEEDS = {1: "o", 2: "s", 3: "^"}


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


def plot(groups, field, output_dir):
    titles = {1: "Solver objective", 2: "Measured GPU time"}
    subtitles = {
        1: "One point per seed and checkpoint. The graph normalization constant is removed.",
        2: "Each point is the median of five synchronized GPU times. Only completed replays are shown.",
    }
    fig, grid = plt.subplots(2, 4, figsize=(15, 7.6), dpi=144)
    fig.subplots_adjust(left=.085, right=.985, bottom=.14, top=.80, wspace=.30, hspace=.55)
    fig.text(.085, .945, titles[field], weight="bold", size=19, color="#24243a")
    fig.text(.085, .899, subtitles[field], size=10, color="#55576a")
    for col, (workload, label) in enumerate(WORKLOADS.items()):
        for row, mesh in enumerate((4, 8)):
            ax = grid[row, col]
            if (mesh, workload) not in PANEL_KEYS:
                ax.set_axis_off()
                ax.text(.5, .47, "4-GPU case omitted", ha="center", color="#777a88",
                        transform=ax.transAxes, fontsize=9)
                ax.set_title(label, fontsize=11, loc="left", weight="bold", pad=12)
                continue
            ax.set_title(label, fontsize=11, loc="left", weight="bold", pad=12)
            if col == 0:
                ax.set_ylabel(f"{mesh} V100 GPUs\nSeconds", fontsize=10)
            ax.set_xlim(-.48, len(POSITIONS) - .52)
            ax.set_xticks(range(len(LABELS)), LABELS)
            ax.grid(axis="y", color="#e6e7ed", lw=.65)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#afb1bf")
            ax.tick_params(labelsize=7.6, length=2, pad=4)
            ax.axvline(.5, color="#e5e6ee", lw=.8)
            values = [r[field] for solver, checkpoint in POSITIONS
                      for r in groups[mesh, workload, solver, checkpoint] if r[field] is not None]
            if not values:
                ax.text(.5, .5, "No available values", ha="center", va="center",
                        transform=ax.transAxes, color="#777a88", fontsize=9)
                ax.set_yticks([])
                continue
            comparison = [r[field] for count in (4, 8) for solver, checkpoint in POSITIONS
                          for r in groups[count, workload, solver, checkpoint] if r[field] is not None]
            low, high = min(comparison), max(comparison)
            if high / low > 4:
                ax.set_yscale("log")
                ax.set_ylim(low / 1.24, high * 1.22)
                ticks = [mantissa * 10**exp for exp in range(-2, 5) for mantissa in (1, 2, 5)]
                ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if low / 1.24 <= t <= high * 1.22]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.text(.98, .97, "Log scale", ha="right", va="top", fontsize=7,
                        color="#777a88", transform=ax.transAxes)
            else:
                pad = max((high - low) * .17, high * .035)
                ax.set_ylim(max(0, low - pad), high + pad)
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            for loc, (solver, checkpoint) in enumerate(POSITIONS):
                points = [(p[0], p[field]) for p in groups[mesh, workload, solver, checkpoint]
                          if p[field] is not None]
                if not points:
                    ax.text(loc, .045, "—", color="#777a88", ha="center", fontsize=9,
                            transform=ax.get_xaxis_transform())
                    continue
                if len(points) < len(SEEDS):
                    ax.text(loc, .023, f"n={len(points)}", color="#6e4a36", ha="center",
                            va="bottom", fontsize=7.5, transform=ax.get_xaxis_transform())
                ax.plot([loc - .19, loc + .19], [median(p[1] for p in points)] * 2,
                        lw=1.5, color="#66697a", alpha=.62, zorder=2)
                for seed, x, value in swarm_positions(ax, loc, points):
                    ax.scatter(x, value, marker=SEEDS[seed], s=34, color=COLORS[solver],
                               edgecolor="white", linewidth=.5, zorder=3)
                    if field == 2 and any(p[0] == seed and p[3] != .90
                                          for p in groups[mesh, workload, solver, checkpoint]):
                        ax.scatter(x, value, marker="o", s=96, facecolors="none",
                                   edgecolor="#312d50", linewidth=1.1, zorder=4)
    handles = [
        *(Line2D([], [], linestyle="", marker=marker, color="#55576a",
                 label=f"Seed {seed}", markersize=6) for seed, marker in SEEDS.items()),
        Line2D([], [], color="#66697a", label="Median across available seeds", lw=1.5),
        Line2D([], [], linestyle="", label="n = available seeds when fewer than 3"),
    ]
    if field == 2 and any(p[2] is not None and p[3] != .90
                          for points in groups.values() for p in points):
        handles.append(Line2D([], [], linestyle="", marker="o", markerfacecolor="none",
                              color="#312d50", label="Alternate preallocation"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.08, .045),
               ncol=len(handles), frameon=False, fontsize=9)
    basename = output_dir / ("solver-objective-swarm" if field == 1 else "gpu-time-swarm")
    for extension in (".pdf", ".png"):
        fig.savefig(basename.with_suffix(extension), dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    groups = read_csv(args.csv)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for field in (1, 2):
        plot(groups, field, args.out_dir)


if __name__ == "__main__":
    main()

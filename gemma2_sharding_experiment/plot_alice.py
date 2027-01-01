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
            if row["checkpoint"] == "returned" or row.get("show") == "False":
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


def plot(groups, output_dir, caption="", statuses=None):
    """One pair per visible solver budget with fixed seed order on both sides."""
    seeds = sorted({p[0] for group in groups.values() for p in group})
    alternate = any(p[2] is not None and p[3] != .90
                    for group in groups.values() for p in group)
    fig = plt.figure(figsize=(20, 15), dpi=144, facecolor="white")
    ink, grey = "#172b43", "#52657b"
    fig.text(.064, .963, "Gemma 2 27B   /   V100 sharding" + ("   ·   " + caption if caption else ""), fontsize=18 if caption else 22, color=ink,
             weight="bold", va="center")
    fig.text(.064, .934, f"{len(seeds)} seeds per solver   ·   Each pair shows objective on the left and measured GPU time on the right, in seconds.",
             fontsize=11, color=grey)
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color=ink, label="Solver objective"),
        Line2D([], [], marker="o", linestyle="", color=ink, label="Measured GPU time"),
        Line2D([], [], color=ink, label="Median", lw=1.5),
    ]
    if alternate:
        handles.append(Line2D([], [], linestyle="", marker="o", markerfacecolor="none",
                              markersize=10, color=ink, label="Alternate preallocation"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.975, .975),
               ncol=len(handles), frameon=False, fontsize=10)
    offsets = seed_positions(seeds)
    size = 26 if len(seeds) <= 5 else 11
    pairs = []
    for mesh, left in [(4, .064), (8, .543)]:
        fig.text(left, .894, f"{mesh} V100 GPUs", color=ink, weight="bold", fontsize=15)
        fig.text(left+.091, .894, "Single host" if mesh == 4 else "Two hosts, four GPUs each",
                 color=grey, fontsize=10)
        for row, (workload, title) in enumerate(WORKLOADS.items()):
            if (mesh, workload) not in PANEL_KEYS:
                continue
            bottom = .704-row*.210
            top = bottom+.139
            fig.text(left, top+.013, title, size=11, color=ink, weight="bold")
            comparison = [p[f] for count in (4, 8) for solver, cut in POSITIONS
                          for p in groups[count, workload, solver, cut]
                          for f in (1, 2) if p[f] is not None]
            ax = fig.add_axes([left, bottom, .427, .139])
            positions = [(solver, cut) for solver, cut in POSITIONS
                         if groups[mesh, workload, solver, cut]]
            if not positions:
                positions = POSITIONS
            ax.set_xlim(-.53, 2 * len(positions) - .47)
            ax.set_xticks(range(2 * len(positions)), ["Obj.", "GPU"] * len(positions))
            if len(positions) < len(POSITIONS):
                fig.text(left + .425, top + .013, "Later checkpoints omitted after optimality",
                         fontsize=8, ha="right", color=grey)
            ax.tick_params(labelsize=8, length=0, pad=5, colors=grey)
            ax.set_ylabel("Seconds", fontsize=9, color=grey, labelpad=5)
            ax.grid(axis="y", color="#dce3ec", lw=.65)
            ax.set_axisbelow(True)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#bcc8d6")
            for loc, (solver, cut) in enumerate(positions):
                name = "IOPDDL" if solver == "iopddl" else "CP-SAT"
                if loc % 2 == 0:
                    ax.axvspan(2*loc-.5, 2*loc+1.5, color="#f4f7fb", zorder=-1)
                if loc:
                    ax.axvline(2*loc-.5, color="#d5dde6", lw=.6)
                ax.text(2*loc+.5, -.128, f"{name} · {cut//60} min",
                        ha="center", va="top", fontsize=8.5, color=COLORS[solver],
                        weight="bold", transform=ax.get_xaxis_transform())
            if not comparison:
                ax.set_yticks([])
                continue
            low, high = min(comparison), max(comparison)
            if high/low > 4:
                ax.set_yscale("log")
                lo, hi = low/1.26, high*1.22
                ax.set_ylim(lo, hi)
                ticks = [v*10**e for e in range(-4, 6) for v in (1, 2, 5)]
                ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
                ax.yaxis.set_minor_locator(NullLocator())
                fig.text(left+.425, top+.013, "Log scale", fontsize=8, ha="right", color=grey)
            else:
                pad = max((high-low)*.16, high*.035)
                ax.set_ylim(max(0, low-pad), high+pad)
                ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))

            def coord(x, y):
                xx, yy = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
                return xx*2000, (1-yy)*1500

            for loc, (solver, cut) in enumerate(positions):
                data = groups[mesh, workload, solver, cut]
                color = COLORS[solver]
                for seed, objective, runtime, fraction in sorted(data):
                    x = loc*2+offsets[seed]
                    x1, y1 = coord(x, objective or low)
                    x2, y2 = coord(x+1, runtime or low)
                    method = "IOPDDL" if solver == "iopddl" else "CP-SAT"
                    label_text = f"{mesh} GPUs · {title} · {method} {cut//60} min · seed {seed}"
                    width = (x2-x1)*min(.15, .78/max(1, len(seeds)-1))
                    if statuses:
                        state = statuses[mesh, workload, solver, cut, seed]
                        if state != "ok":
                            label_text += " · " + state
                            xpos = x + 1 if objective else x
                            ax.text(xpos, .095, state[0], ha="center", va="center",
                                    color=grey if state == "Pending" else "#a33424",
                                    fontsize=5 if len(seeds) > 5 else 7, weight="bold", transform=ax.get_xaxis_transform(),
                                    bbox=dict(facecolor="white", edgecolor="none", pad=.25))
                    pairs.append([label_text, x1, x2, y1 if objective else None, y2 if runtime else None,
                                  (1-top)*1500, (1-bottom)*1500, width, objective, runtime, fraction])
                for field in (1, 2):
                    center = loc*2+field-1
                    points = [(p[0], p[field], p[3]) for p in data if p[field] is not None]
                    if not points:
                        ax.text(center, .04, "—", color=grey, ha="center",
                                transform=ax.get_xaxis_transform())
                        continue
                    if len(points) < len(seeds):
                        ax.text(center, .018, f"n={len(points)}", color="#734924", ha="center",
                                va="bottom", fontsize=7, transform=ax.get_xaxis_transform())
                    mid = median(v for _, v, _ in points)
                    ax.plot([center-.425, center+.425], [mid]*2, lw=1.2, color=ink, zorder=2)
                    for seed, value, fraction in points:
                        x = center+offsets[seed]
                        ax.scatter(x, value, marker=SEEDS[seed], s=size,
                                   facecolor="white" if field == 1 else color,
                                   edgecolor=color if field == 1 else "white",
                                   linewidth=.8 if field == 1 else .28, zorder=3)
                        if field == 2 and fraction != .90:
                            ax.scatter(x, value, marker="o", s=size*3.1, facecolors="none",
                                       edgecolor=ink, linewidth=1, zorder=4)
    fig.text(.064, .218, "Reading the pairs", weight="bold", color=ink, size=13)
    fig.text(.064, .194, "Each budget has two adjacent ticks. Read from the solver objective (Obj.) to the measured\n"
             "time (GPU) immediately to its right. Seed order stays fixed across the pair.\n\n"
             "Only the graph normalization constant is removed from the objective. Each GPU point is the\n"
             "median of five synchronized measurements. Counts mark groups with missing values.\n\n"
             "Left and right panels share the same scale for each workload. The long prompt runs on eight GPUs only.",
             fontsize=10, color=grey, linespacing=1.46, va="top")
    if statuses:
        fig.text(.064, .071, "U  Unmeasured     M  Memory cap     F  Failed     P  Pending     N  No incumbent",
                 color=ink, size=10, weight="bold")
    handles = [Line2D([], [], linestyle="", marker=SEEDS[k], color=grey, label=f"Seed {k}",
                      markersize=6) for k in seeds]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.058, .009),
               ncol=len(seeds), frameon=False, fontsize=9, columnspacing=1.8)
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"alice-swarm.{extension}", dpi=200)
    from paired_view import write_view
    write_view(output_dir / "alice-swarm", pairs)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--caption", default="", help="Optional pilot label")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    statuses = None
    if args.caption:
        statuses = {}
        with args.csv.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["checkpoint"] == "returned" or row.get("show") == "False":
                    continue
                key = (int(row["mesh"]), row["workload"], row["solver"],
                       int(row["checkpoint"]), int(row["seed"]))
                state = row["status"]
                statuses[key] = {
                    "ok": "ok", "unmeasured": "Unmeasured",
                    "over_budget": "Memory cap", "no_incumbent": "No incumbent",
                }.get(state, "Failure" if "failed" in state else "Pending")
    plot(read_csv(args.csv), args.out_dir, args.caption, statuses)


if __name__ == "__main__":
    main()

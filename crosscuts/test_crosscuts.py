"""Small tests of the transformations, seed grid and censored statistics."""

import gzip
import json
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from prepare import (
    PAIRS,
    PLANS,
    SEEDS,
    INFINITE_COST,
    components,
    equality,
    evaluate,
    original_ids,
    partition,
    signatures,
)
from pricing import NODE_PRICES, SCALE, price_and_merge, solve, solver_for
from report import RESULTS, collect, aggregate, read, references, report, summarize
from trial import ARMS, mapping


class CrosscutTests(unittest.TestCase):
    def test_xla_submission(self):
        result = subprocess.check_output(
            [sys.executable, Path(__file__).with_name("submit.py"), "--xla-only", "--dry-run"],
            text=True,
        ).splitlines()
        self.assertEqual(len(result), 4)
        self.assertIn("prepare.slurm", result[0])
        indices = []
        for line in result[1:3]:
            self.assertTrue(line.endswith("trial xla"))
            array = line.split("--array=")[1].split("%")[0]
            indices.extend(map(int, array.split(",")))
        self.assertCountEqual(indices, range(160))
        self.assertIn("--xla-only", result[-1])

    def test_reuse_rejects_mismatched_graphs_and_old_backend(self):
        with TemporaryDirectory() as temp, patch("report.WORK", Path(temp)):
            root = Path(temp)
            dest = root / "report"
            inputs = root / "inputs"
            inputs.mkdir()
            for pair in PAIRS:
                (inputs / f"{pair}.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Graph changes"):
                collect(dest, reuse=True)
            graphs = read(RESULTS / "graphs.csv")
            for pair in PAIRS:
                manifest = {r["variant"]: {"sha256": r["sha256"]}
                            for r in graphs if r["pair"] == pair}
                (inputs / f"{pair}.json").write_text(json.dumps(manifest))
            with gzip.open(RESULTS / "convergence.jsonl.gz", "rt") as stream:
                for r in map(json.loads, stream):
                    if r["solver"] == "xla":
                        folder = root / "runs/xla" / r["pair"] / r["variant"] / str(r["seed"])
                        folder.mkdir(parents=True)
                        (folder / "result.json").write_text(json.dumps(dict(r, origin=0)))
            # Replaying the published rerun must preserve every per-seed result.
            collect(dest, reuse=True)
            report(dest)
            for name in ("trials.csv", "medians.csv", "costs.csv", "tables.md"):
                self.assertEqual((dest / name).read_bytes(), (RESULTS / name).read_bytes())

            # Exercise the version guard with an explicitly incompatible build.
            one_trial = next((root / "runs/xla").glob("*/*/*/result.json"))
            record = json.loads(one_trial.read_text())
            record["ortools"] = "unknown"
            one_trial.write_text(json.dumps(record))
            invalid = root / "invalid"
            with self.assertRaisesRegex(ValueError, "OR-Tools 9.12"):
                collect(invalid, reuse=True)
            self.assertFalse((invalid / "convergence.jsonl.gz").exists())

    def test_s10_routes(self):
        routes = {(p, v) for p in PAIRS for v in ("node", "both") if solver_for(p, v) == "toulbar"}
        self.assertEqual(routes, {("DN", "node"), ("IR", "node")})
        self.assertEqual(set(PLANS), {"DN-node", "DN-both", "IR-node", "IR-both"})

    def test_prices_precede_contraction(self):
        # Both tied nodes have odd usage. Pricing the sum would charge one too much.
        graph = dict(
            nodes=dict(
                costs=[[3, 5], [2, 4], [6, 9]],
                usages=[[1, 3], [3, 1], [4, 4]],
                intervals=[[0, 2], [0, 1], [1, 2]],
            ),
            edges=dict(
                nodes=[[0, 1], [1, 0], [2, 0]],
                costs=[equality(2), [2, 0, 0, 7], [5, 1, 2, 3]],
            ),
            usage_limit=7,
        )
        plan = [0, 0, 1]
        reduced, hint, cap, correction = price_and_merge(graph, plan, [(0, SCALE // 2)])
        self.assertEqual(hint, [0, 1])
        self.assertEqual(cap, evaluate(graph, plan) + 1)
        self.assertEqual(correction, 3)
        for a, b in product(range(2), repeat=2):
            self.assertEqual(evaluate(reduced, [a, b]), evaluate(graph, [a, a, b]) + 1)
        for bad in ([(0, -1)], [(2, 1)], [(0, 1), (0, 2)]):
            with self.assertRaises(ValueError):
                price_and_merge(graph, plan, bad)

        def oracle(problem, start, remaining, emit):
            self.assertEqual(start["toulbar"]["prices"], [])
            self.assertEqual(start["cost"], cap)
            emit(cap - 1, "vac", 0)

        events = []
        with patch.dict(sys.modules, {"_toulbar": SimpleNamespace(solve=oracle)}):
            with patch.dict(NODE_PRICES, {"test": [(0, SCALE // 2)]}):
                solve(graph, "test", plan, 1, lambda: 60, lambda *e: events.append(e))
        self.assertEqual(events, [(cap - 1 - correction, "vac", 0)])

    def test_s10_uses_saved_plans_and_preserves_s11(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            for name in ("convergence.jsonl.gz", "bounds.csv"):
                copyfile(RESULTS / name, dest / name)
            report(dest)
            for row in read(dest / "costs.csv"):
                key = f"{row['pair']}-{row['variant']}"
                if key in PLANS:
                    self.assertEqual(int(row["feasible"]), PLANS[key]["cost"])
                    if row["variant"] == "both":
                        self.assertLess(int(row["feasible"]), int(row["median_reference"]))
                    else:
                        self.assertEqual(row["lower"], row["toulbar"])
            for name in ("trials.csv", "medians.csv"):
                self.assertEqual((dest / name).read_bytes(), (RESULTS / name).read_bytes())

    def test_nodes_can_reconnect_across_a_mismatch(self):
        costs = [[0, 3], [0, 2], [0, 3], [0, 3]]
        groups = list(components([(0, 1), (1, 2), (2, 3)]))
        ties = partition(groups, list(map(tuple, costs)), costs)
        self.assertEqual(ties, {(0, 2): equality(2), (0, 3): equality(2)})

    def test_orientation_multiplicity_and_unaligned_peers(self):
        members = {0: 0, 1: 0, 2: 2, 3: 2}
        costs = [[1, 2]] * 5
        a, b = [0, 1, 2, 0], [1, 2, 0, 4]
        edges = {(0, 2): a, (0, 3): b, (1, 3): a, (1, 2): b}

        def same(graph):
            s = signatures(costs, graph, members)
            return s[0] == s[1]

        self.assertTrue(same(edges))
        self.assertTrue(same({**edges, (0, 4): equality(2)}))
        self.assertFalse(same({**edges, (0, 4): a}))
        self.assertFalse(same({**edges, (0, 3): a}))
        del edges[1, 3]
        self.assertFalse(same(edges))
        self.assertFalse(same({**edges, (3, 1): a}))

    def test_restore_pruned_indices(self):
        costs = [[INFINITE_COST, 1], [1, 1], [1, 1]]
        edges = {(1, 2): equality(2), (0, 1): equality(2)}
        self.assertEqual(original_ids(costs, edges), [[1], [1], [1]])

    def test_grid(self):
        for solver, arms in ARMS.items():
            tasks = [mapping(solver, task) for task in range(160)]
            self.assertCountEqual(tasks, list(product(PAIRS, arms, SEEDS)))

    def test_censoring_and_clocks(self):
        trials = []
        for i, seed in enumerate(SEEDS):
            r = dict(
                pair="CM",
                variant="node",
                solver="xla",
                seed=seed,
                status="FEASIBLE",
                job="",
                host="",
                budget_s=600,
                wall_s=615,
                setup_s=15,
                peak_rss_kib=1,
                events=[
                    dict(elapsed_s=3, cost=None),
                    dict(elapsed_s=305, cost=500 + i),
                    dict(elapsed_s=609, cost=500 if i < 5 else 501),
                ],
            )
            trials.append(summarize(r, 100))
        self.assertIsNone(trials[0]["wall_300"])
        self.assertEqual(trials[0]["solve_300"], 500)
        self.assertEqual(trials[2]["wall_600"], 502)
        self.assertEqual(trials[2]["solve_600"], 500)
        self.assertEqual(aggregate(trials)["hit_5x_s_hits"], 5)
        self.assertIsNone(aggregate(trials)["hit_5x_s"])
        trials[5]["hit_5x_s"] = 401
        self.assertEqual(aggregate(trials)["hit_5x_s"], 609)
        with self.assertRaises(ValueError):
            aggregate(trials[1:])

    def test_frozen_denominators(self):
        self.assertEqual(
            references(),
            {
                "CM": (49929106100, 49928157537),
                "DN": (201609091500, 199470115118),
                "EO": (222497218500, 221037851984),
                "IR": (370662352000, 367060921200),
            },
        )


if __name__ == "__main__":
    unittest.main()

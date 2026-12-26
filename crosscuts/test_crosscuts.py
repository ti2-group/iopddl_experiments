"""Small tests of the transformations, seed grid and censored statistics."""

import unittest
from itertools import product

from prepare import (
    PAIRS,
    SEEDS,
    INFINITE_COST,
    components,
    equality,
    original_ids,
    partition,
    signatures,
)
from report import aggregate, references, summarize
from trial import ARMS, mapping


class CrosscutTests(unittest.TestCase):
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

"""Offline checks for trial design and strict cost scoring."""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from run import ARMS, SEEDS, INSTANCES, trial, checkpoint, budget
from report import audit, summary


class DesignTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual({trial(i) for i in range(250)}, set(product(INSTANCES, SEEDS)))
        self.assertEqual(ARMS, {"native": (1,), "segment": (1, 2)})
        self.assertEqual([budget(i) for i in INSTANCES],
                         [t for t in (60, 120, 180, 240, 300) for _ in range(5)])

    def test_strict_checkpoints(self):
        events = [dict(solve_s=t, elapsed_s=t + 2, cost=cost) for t, cost in
                  [(4, None), (59, 12), (60, 11), (60.01, 10), (120, 9), (121, 8)]]
        self.assertIsNone(checkpoint(events, "elapsed_s", 60))
        self.assertEqual(checkpoint(events, "solve_s", 60)["cost"], 11)
        self.assertEqual(checkpoint(events, "solve_s", 120)["cost"], 9)
        self.assertEqual(checkpoint(events, "elapsed_s", 120)["cost"], 10)

    def test_missing_result(self):
        with TemporaryDirectory() as output, patch("report.OUTPUT", Path(output)):
            row = audit("segment", 0)
        self.assertEqual((row["instance"], row["seed"], row["arm"]), ("A", 1, "segment"))
        self.assertEqual(row["status"], "MISSING_RESULT")
        self.assertEqual((row["budget_s"], row["limit_s"]), (60, 120))
        self.assertIsNone(row["solve_s_1x_cost"])
        self.assertIsNone(row["solve_s_1x_time"])

    def test_missing_incumbents(self):
        ref = dict(instance="A", node_median="10", budget_s="60")
        bound = dict(lower_bound="1", solver="cp_sat")
        group = [dict(arm="native", status="FEASIBLE", solve_s_1x_cost=i,
                      peak_rss_gib=1, rss_over_32_gib=False) for i in range(1, 11)]
        for row in group[6:]:
            row.update(status="NO_SOLUTION_RETURNED", solve_s_1x_cost=None)
        self.assertEqual(summary(group, "solve_s", 1, ref, bound)["median"], 5.5)
        group[5].update(status="NO_SOLUTION_RETURNED", solve_s_1x_cost=None)
        self.assertIsNone(summary(group, "solve_s", 1, ref, bound)["median"])

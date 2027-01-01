"""Small CPU-only checks for profile selection and assignment remapping."""
from copy import deepcopy
import sys
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment import price_path
from map_assignment import INFINITY, map_strategies, validate_assignment


class ProfileTest(TestCase):
    def test_select(self):
        with patch.dict(os.environ, ALICE_PRICE_PROFILE="campaign"):
            self.assertEqual(price_path("8", "sft").parent.name, "alice-prices")
        with patch.dict(os.environ, ALICE_PRICE_PROFILE="volta"), patch("sys.prefix", "/nonexistent"):
            self.assertEqual(price_path("8", "inference-long").name, "inference-long-8.json")
            self.assertEqual(price_path("8", "inference-medium").name, "inference-8.json")
            self.assertEqual(price_path("4", "inference-short").name, "inference-4.json")
            self.assertEqual(price_path("8", "sft").name, "sft-8.json")

    def test_revised(self):
        with patch.dict(os.environ, ALICE_PRICE_PROFILE="volta-revised"), patch("sys.prefix", "/nonexistent"):
            self.assertEqual(price_path("8", "sft").name, "sft-revised-8.json")
            self.assertEqual(price_path("4", "sft").name, "sft-4.json")
            self.assertEqual(price_path("8", "inference-long").name, "inference-long-8.json")

    def test_mixed(self):
        with patch.dict(os.environ, ALICE_PRICE_PROFILE="volta-mixed"), patch("sys.prefix", "/nonexistent"):
            self.assertEqual(price_path("8", "sft").name, "sft-mixed-8.json")
            self.assertEqual(price_path("4", "sft").name, "sft-4.json")
            self.assertEqual(price_path("8", "inference-medium").name, "inference-8.json")
            self.assertEqual(price_path("8", "inference-long").name, "inference-long-8.json")

    def test_preserved(self):
        with patch.dict(os.environ, ALICE_PRICE_PROFILE="volta-preserved"), patch("sys.prefix", "/nonexistent"):
            self.assertEqual(price_path("8", "sft").name, "sft-preserved-8.json")
            self.assertEqual(price_path("4", "sft").name, "sft-4.json")
            self.assertEqual(price_path("8", "inference-medium").name, "inference-8.json")
            self.assertEqual(price_path("8", "inference-long").name, "inference-long-8.json")

    def test_map(self):
        source = {
            "reference_plan": {
                "instruction_names": ["a", "b", "c"],
                "opcodes": ["select", "reshape", "dot"],
                "follow": [-1, -1, -1],
                "strategy_names": [["tiled"], ["partial", "{replicated}"], ["row", "col"]],
                "strategy_input_shardings": [
                    ["tiled"], ["partial", "R"],
                    ["row src=1:[{devices=[8,1]<=[8]}],", "col src=1:[{replicated}],"],
                ],
            },
            "problem": {
                "nodes": {"intervals": [[0, 2], [1, 3], [2, 4]],
                          "costs": [[0], [0, 0], [4, 4]], "usages": [[20], [40, 100], [50, 50]]},
                "edges": {"nodes": [[0, 1], [1, 2]], "costs": [[3, 17], [2, 2, 0, 0]]},
                "usage_limit": 150,
            },
        }
        revised = deepcopy(source)
        revised["problem"]["edges"]["costs"][1][1] = INFINITY
        self.assertEqual(map_strategies(source, revised, (0, 0, 0)), ((0, 0, 0), {}))
        choices, edits = map_strategies(source, revised, (0, 0, 1))
        self.assertEqual((choices, edits), ((0, 1, 1), {1: 1}))
        self.assertEqual(validate_assignment(revised["problem"], choices), (21, 150))
        revised["problem"]["usage_limit"] = 149
        with self.assertRaises(ValueError):
            validate_assignment(revised["problem"], choices)

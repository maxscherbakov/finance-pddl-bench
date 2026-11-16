"""Contract tests for the final benchmark selection and expansion grid."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmark_builder import (  # noqa: E402
    ACTION_VALUES,
    EXPANSION_GRID,
    PREDICATE_VALUES,
    SAMPLE_VERIFY_CONFIGS,
    TOPOLOGIES,
    TYPE_VALUES,
    _matches_only,
    _verify_required,
    validate_topologies,
)


class ExpansionGridTests(unittest.TestCase):
    def test_cartesian_product_is_27_cells(self):
        self.assertEqual(len(ACTION_VALUES) * len(TYPE_VALUES) * len(PREDICATE_VALUES), 27)
        self.assertEqual(len(EXPANSION_GRID), 27)

    def test_grid_values_and_unique_slugs(self):
        slugs = {config["config"] for config in EXPANSION_GRID}
        self.assertEqual(len(slugs), 27)
        self.assertEqual(
            {config["add_actions"] for config in EXPANSION_GRID},
            set(ACTION_VALUES),
        )
        self.assertEqual(
            {config["add_types"] for config in EXPANSION_GRID},
            set(TYPE_VALUES),
        )
        self.assertEqual(
            {config["add_predicates"] for config in EXPANSION_GRID},
            set(PREDICATE_VALUES),
        )


class TopologyRegistryTests(unittest.TestCase):
    def test_exactly_35_unique_topologies(self):
        ids = [topology["topology_id"] for topology in TOPOLOGIES]
        self.assertEqual(len(ids), 35)
        self.assertEqual(len(set(ids)), 35)

    def test_all_sources_exist(self):
        self.assertEqual(validate_topologies(), [])

    def test_expected_family_distribution(self):
        counts = {}
        for topology in TOPOLOGIES:
            counts[topology["family"]] = counts.get(topology["family"], 0) + 1
        self.assertEqual(
            counts,
            {
                "linear": 4,
                "bottleneck": 8,
                "chain": 8,
                "mesh": 4,
                "graph": 4,
                "graph_sync": 4,
                "producer_consumer": 1,
                "cycles": 2,
            },
        )


class RunSelectionTests(unittest.TestCase):
    def test_only_selector_is_exact_unless_starred(self):
        self.assertTrue(_matches_only("graph_d5_b4", "graph_d5_b4"))
        self.assertFalse(
            _matches_only("graph_d5_b4_cross_sync_low", "graph_d5_b4")
        )
        self.assertTrue(
            _matches_only("graph_d5_b4_cross_sync_low", "graph_d5_b4*")
        )

    def test_verify_policy(self):
        baseline, maximum = SAMPLE_VERIFY_CONFIGS
        self.assertFalse(_verify_required("none", maximum))
        self.assertTrue(_verify_required("all", "a00_t00_p04"))
        self.assertTrue(_verify_required("sample", baseline))
        self.assertTrue(_verify_required("sample", maximum))
        self.assertFalse(_verify_required("sample", "a05_t03_p04"))
        self.assertTrue(
            _verify_required(["a05_t03_p04"], "a05_t03_p04")
        )


if __name__ == "__main__":
    unittest.main()

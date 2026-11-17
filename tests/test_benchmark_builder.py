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
    DATASET_VARIANTS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_VARIANT_IDS,
    DEFAULT_VARIANTS_ROOT,
    CYCLIC_OPTIMAL_FALLBACKS,
    EXPANSION_GRID,
    PLANNER_MODE,
    PREDICATE_VALUES,
    PRODUCER_CONSUMER_OPTIMAL,
    SAMPLE_VERIFY_CONFIGS,
    TOPOLOGIES,
    TYPE_VALUES,
    _matches_only,
    _verify_required,
    parse_args,
    resolve_variant_ids,
    split_valid_topologies,
    validate_topologies,
    variant_output_root,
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


class DatasetVariantTests(unittest.TestCase):
    def test_variant_registry(self):
        ids = [variant["id"] for variant in DATASET_VARIANTS]
        self.assertEqual(ids, list(DEFAULT_VARIANT_IDS))
        self.assertEqual(
            ids,
            ["base", "shuffled", "suboptimal", "suboptimal_config_3_2_3_4"],
        )
        self.assertEqual(resolve_variant_ids(None), ids)
        self.assertEqual(resolve_variant_ids("all"), ids)
        self.assertEqual(
            resolve_variant_ids("shuffled,base"), ["base", "shuffled"]
        )
        with self.assertRaises(ValueError):
            resolve_variant_ids("unknown")

    def test_all_topologies_exist_in_every_variant(self):
        for variant in DATASET_VARIANTS:
            with self.subTest(variant=variant["id"]):
                self.assertEqual(
                    validate_topologies(TOPOLOGIES, variant["source_root"]), []
                )

    def test_variant_output_roots(self):
        self.assertEqual(
            variant_output_root("base"), os.path.abspath(DEFAULT_OUTPUT_ROOT)
        )
        self.assertEqual(
            variant_output_root("shuffled"),
            os.path.abspath(os.path.join(DEFAULT_VARIANTS_ROOT, "shuffled")),
        )
        custom = variant_output_root(
            "suboptimal", output_root="/tmp/custom/benchmark"
        )
        self.assertEqual(
            custom, os.path.abspath("/tmp/custom/benchmark_variants/suboptimal")
        )

    def test_empty_source_is_excluded(self):
        variant = next(
            item for item in DATASET_VARIANTS
            if item["id"] == "suboptimal_config_3_2_3_4"
        )
        buildable, excluded = split_valid_topologies(
            TOPOLOGIES, variant["source_root"]
        )
        self.assertEqual(len(buildable), len(TOPOLOGIES) - 1)
        self.assertEqual(
            [item["topology_id"] for item in excluded], ["graph_d3_b4"]
        )
        self.assertIn("empty problem.pddl", excluded[0]["reason"])


class CyclicFallbackTests(unittest.TestCase):
    def test_only_the_two_hard_topologies_use_the_fallback(self):
        self.assertEqual(
            CYCLIC_OPTIMAL_FALLBACKS,
            {
                "cycles_b20_battery_low": "battery",
                "cycles_b20_loc_high": "location",
            },
        )


class ProducerConsumerTests(unittest.TestCase):
    def test_only_the_producer_topology_uses_the_structural_handler(self):
        self.assertEqual(
            PRODUCER_CONSUMER_OPTIMAL,
            {"producer_consumer_b5_cycles3": "producer_consumer"},
        )
        topology_ids = {topology["topology_id"] for topology in TOPOLOGIES}
        self.assertTrue(set(PRODUCER_CONSUMER_OPTIMAL) <= topology_ids)


class PlannerModeTests(unittest.TestCase):
    def test_optimal_is_default(self):
        args = parse_args([])
        self.assertEqual(args.planner_mode, "optimal")
        self.assertEqual(args.planner_mode, PLANNER_MODE)
        self.assertEqual(args.planner_timeout, 300)

    def test_no_timeout_is_accepted(self):
        args = parse_args(["--planner-timeout", "0"])
        self.assertEqual(args.planner_timeout, 0)

    def test_legacy_mode_is_available(self):
        args = parse_args(["--planner-mode", "lama-first"])
        self.assertEqual(args.planner_mode, "lama-first")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["--planner-mode", "greedy"])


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

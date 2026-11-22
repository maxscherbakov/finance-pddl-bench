"""Contract tests for the final benchmark selection and expansion grid."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_generator.benchmark_builder import (  # noqa: E402
    PACK_PATH,
    build_dataset,
    ACTION_VALUES,
    DATASET_VARIANTS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_VARIANT_IDS,
    DEFAULT_VARIANTS_ROOT,
    CYCLIC_OPTIMAL_FALLBACKS,
    EXPANSION_GRID,
    PLANNER_DIR,
    PLANNER_MODE,
    PREDICATE_VALUES,
    PRODUCER_CONSUMER_OPTIMAL,
    SAMPLE_VERIFY_CONFIGS,
    TOPOLOGIES,
    TYPE_VALUES,
    _abstract_matches_planner,
    _matches_only,
    _verify_required,
    parse_args,
    resolve_variant_ids,
    split_valid_topologies,
    validate_topologies,
    variant_output_root,
)

from step_generator.downward_utils import run_optimal_planner  # noqa: E402
from step_generator.pddl_expander import PDDLExpander  # noqa: E402
from pddl_parser import parse_pddl, unparse_pddl  # noqa: E402

DATA_ROOT = os.path.join(ROOT, "data", "planbench_data")
PLANNER_AVAILABLE = (
    os.path.isfile(os.path.join(PLANNER_DIR, "fast-downward.py"))
    and os.path.isdir(os.path.join(PLANNER_DIR, "builds", "release"))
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
                "graph": 3,
                "graph_sync": 5,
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
        # The registry no longer references the upstream empty
        # ``experiment_graph/depth_3/node_branches_4`` folder (its plain
        # ``graph_d3_b4`` cell was replaced by the cross-sync variant), so no
        # registered topology is excluded.  The exclusion logic itself is
        # covered with a synthetic topology.
        for variant in DATASET_VARIANTS:
            with self.subTest(variant=variant["id"]):
                buildable, excluded = split_valid_topologies(
                    TOPOLOGIES, variant["source_root"]
                )
                self.assertEqual(len(buildable), len(TOPOLOGIES))
                self.assertEqual(excluded, [])

        data_root = tempfile.mkdtemp(prefix="empty_source_")
        self.addCleanup(shutil.rmtree, data_root, True)
        source = os.path.join(data_root, "broken")
        os.makedirs(source)
        for name in ("domain.pddl", "problem.pddl", "gold_plan.txt"):
            with open(os.path.join(source, name), "w", encoding="utf-8") as handle:
                handle.write("" if name == "problem.pddl" else "(noop)\n")
        topology = {
            "topology_id": "broken",
            "rel_path": "broken",
        }
        buildable, excluded = split_valid_topologies([topology], data_root)
        self.assertEqual(buildable, [])
        self.assertEqual(
            [item["topology_id"] for item in excluded], ["broken"]
        )
        self.assertIn("empty problem.pddl", excluded[0]["reason"])


class VariantShuffleTests(unittest.TestCase):
    def test_shuffle_is_enabled_for_permuted_variants_only(self):
        flags = {
            variant["id"]: variant.get("shuffle", False)
            for variant in DATASET_VARIANTS
        }
        self.assertEqual(
            flags,
            {
                "base": False,
                "shuffled": True,
                "suboptimal": True,
                "suboptimal_config_3_2_3_4": True,
            },
        )

    def test_cli_shuffle_override(self):
        self.assertEqual(parse_args([]).shuffle, "auto")
        self.assertEqual(parse_args(["--shuffle", "on"]).shuffle, "on")
        self.assertEqual(parse_args(["--shuffle", "off"]).shuffle, "off")
        self.assertTrue(parse_args(["--force-shuffle"]).force_shuffle)
        self.assertTrue(
            parse_args(["--no-shuffle-check-mapping"]).no_shuffle_check_mapping
        )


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


class SeedResumeTests(unittest.TestCase):
    """A changed seed must invalidate the expansion cache."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="builder_seed_cache_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write_payload(self, seed=None):
        payload = {"planner_mode": "optimal"}
        if seed is not None:
            payload["seed"] = seed
        with open(
            os.path.join(self.tmp, "expander_result.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(payload, handle)

    def test_same_seed_reuses_the_cache(self):
        self._write_payload(42)
        self.assertTrue(_abstract_matches_planner(self.tmp, "optimal", 42))

    def test_different_seed_invalidates_the_cache(self):
        self._write_payload(42)
        self.assertFalse(_abstract_matches_planner(self.tmp, "optimal", 7))

    def test_legacy_cache_without_seed_is_stale(self):
        self._write_payload()
        self.assertFalse(_abstract_matches_planner(self.tmp, "optimal", 42))


class SeedMetadataTests(unittest.TestCase):
    """Summary and manifest must expose the seed used for the build."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="builder_seed_meta_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.topology = next(
            topology for topology in TOPOLOGIES
            if topology["topology_id"] == "linear_20_b5"
        )
        self.config = next(
            config for config in EXPANSION_GRID
            if config["config"] == "a00_t00_p00"
        )

    def test_summary_and_manifest_record_the_seed(self):
        if not os.path.isdir(DATA_ROOT):
            self.skipTest("planbench_data is not available")
        source = os.path.join(DATA_ROOT, self.topology["rel_path"])
        abstract = os.path.join(
            self.tmp, "abstract",
            self.topology["topology_id"], self.config["config"],
        )
        os.makedirs(abstract, exist_ok=True)
        expander = PDDLExpander(
            parse_pddl(Path(source, "domain.pddl").read_text(encoding="utf-8")),
            parse_pddl(Path(source, "problem.pddl").read_text(encoding="utf-8")),
            {
                "add_actions": self.config["add_actions"],
                "add_types": self.config["add_types"],
                "add_predicates": self.config["add_predicates"],
            },
            main_seed=42,
        )
        expander.process()
        Path(abstract, "domain.pddl").write_text(
            unparse_pddl(expander.domain), encoding="utf-8"
        )
        Path(abstract, "problem.pddl").write_text(
            unparse_pddl(expander.problem), encoding="utf-8"
        )
        Path(abstract, "gold_plan.txt").write_text(
            "(noop a)\n", encoding="utf-8"
        )

        summary = build_dataset(
            source_root=DATA_ROOT,
            output_root=self.tmp,
            topologies=[self.topology],
            configs=[self.config],
            skip_expand=True,
            skip_semantic=True,
            seed=7,
            progress_every=0,
            scope="slice",
        )
        self.assertEqual(summary["seed"], 7)
        with open(summary["summary_path"], encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["seed"], 7)
        with open(
            os.path.join(self.tmp, "manifest.csv"),
            encoding="utf-8",
            newline="",
        ) as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["seed"], "7")


@unittest.skipUnless(
    PLANNER_AVAILABLE, "Fast Downward build is not available"
)
class ShufflePlannerIntegrationTests(unittest.TestCase):
    """End-to-end: expander output -> builder shuffle -> semantic V6 re-solve."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="builder_shuffle_it_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.topology = next(
            topology for topology in TOPOLOGIES
            if topology["topology_id"] == "linear_20_b5"
        )
        self.config = next(
            config for config in EXPANSION_GRID
            if config["config"] == "a15_t07_p08"
        )
        self.source = os.path.join(DATA_ROOT, self.topology["rel_path"])
        self.abstract = os.path.join(
            self.tmp, "abstract",
            self.topology["topology_id"], self.config["config"],
        )
        os.makedirs(self.abstract, exist_ok=True)

    def _prepare_expanded_instance(self):
        expander = PDDLExpander(
            parse_pddl(
                Path(self.source, "domain.pddl").read_text(encoding="utf-8")
            ),
            parse_pddl(
                Path(self.source, "problem.pddl").read_text(encoding="utf-8")
            ),
            {
                "add_actions": self.config["add_actions"],
                "add_types": self.config["add_types"],
                "add_predicates": self.config["add_predicates"],
            },
            main_seed=42,
        )
        expander.process()
        domain_path = os.path.join(self.abstract, "domain.pddl")
        problem_path = os.path.join(self.abstract, "problem.pddl")
        with open(domain_path, "w", encoding="utf-8") as handle:
            handle.write(unparse_pddl(expander.domain))
        with open(problem_path, "w", encoding="utf-8") as handle:
            handle.write(unparse_pddl(expander.problem))

        plan = run_optimal_planner(
            domain_path,
            problem_path,
            plan_file=os.path.join(self.abstract, "gold_plan.txt"),
            planner_dir=PLANNER_DIR,
            timeout=120,
        )
        self.assertTrue(plan.get("success"), plan.get("stderr"))
        return int(plan["steps"])

    def test_builder_shuffle_is_verified_by_the_planner(self):
        gold_steps = self._prepare_expanded_instance()

        summary = build_dataset(
            source_root=DATA_ROOT,
            output_root=self.tmp,
            topologies=[self.topology],
            configs=[self.config],
            skip_expand=True,
            shuffle=True,
            force_shuffle=True,
            verify_planner="all",
            pack_path=PACK_PATH,
            progress_every=0,
            scope="slice",
        )
        self.assertEqual(summary["status_counts"], {"ok": 1})
        self.assertFalse(summary["failures"])

        with open(
            os.path.join(self.tmp, "manifest.csv"), encoding="utf-8", newline=""
        ) as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["shuffle_status"], "ok", row["shuffle_error"])
        self.assertEqual(row["semantic_status"], "ok", row["semantic_error"])
        self.assertEqual(row["checks_passed"], "6/6")
        self.assertEqual(row["planner_success"], "True")
        self.assertEqual(int(row["planner_steps"]), gold_steps)

        self.assertTrue(
            os.path.isfile(os.path.join(self.abstract, "shuffle.json"))
        )

        # The planner re-solves the themed task built from the shuffled
        # abstract problem; a lost precondition/effect would make V6 fail.
        semantic_problem = os.path.join(
            self.tmp, "semantic",
            self.topology["topology_id"], self.config["config"],
            "problem.pddl",
        )
        self.assertIn(
            "transition_channel",
            Path(semantic_problem).read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()

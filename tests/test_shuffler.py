"""Tests for the post-expansion shuffler.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pddl_parser import parse_pddl  # noqa: E402
from semantic_mapper import (  # noqa: E402
    DEFAULT_PACK_PATH,
    build_mapping,
    extract_profile,
    load_pack,
)
from shuffler import (  # noqa: E402
    _section,
    _split_typed_objects,
    shuffle_instance,
    shuffle_tree,
    structure_signature,
)

DATA = os.path.join(ROOT, "data", "planbench_data")
SOURCE = os.path.join(
    DATA, "experiment_scenarios_3_phases", "20_actions_in_phase",
    "linear_without_semantic", "branches_5",
)
SECOND = os.path.join(DATA, "experiment_graph", "depth_3", "node_branches_2")


def _read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def _read_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


class ShufflerTestCase(unittest.TestCase):
    def setUp(self):
        if not os.path.isdir(SOURCE):
            self.skipTest("planbench_data is not available")
        self.tmp = tempfile.mkdtemp(prefix="shuffler_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _source_copy(self, name="case"):
        target = os.path.join(self.tmp, "src", name)
        shutil.copytree(SOURCE, target)
        return target

    def _shuffle(self, name, **kwargs):
        source = self._source_copy(name)
        target = os.path.join(self.tmp, "out", name)
        kwargs.setdefault("seed", 42)
        kwargs.setdefault("check_mapping", True)
        kwargs.setdefault("pack_path", DEFAULT_PACK_PATH)
        record = shuffle_instance(source, target, **kwargs)
        self.assertEqual(record["status"], "ok", record.get("error"))
        return source, target, record


class SingleInstanceTests(ShufflerTestCase):
    def test_structure_is_preserved(self):
        source, target, record = self._shuffle("structure")
        self.assertTrue(record["mapping_stable"])
        self.assertGreater(record["objects"], 1)
        self.assertGreater(record["init_facts"], 1)

        before = structure_signature(
            parse_pddl(_read_text(os.path.join(source, "domain.pddl"))),
            parse_pddl(_read_text(os.path.join(source, "problem.pddl"))),
        )
        after = structure_signature(
            parse_pddl(_read_text(os.path.join(target, "domain.pddl"))),
            parse_pddl(_read_text(os.path.join(target, "problem.pddl"))),
        )
        self.assertEqual(before, after)

    def test_objects_and_init_are_reordered(self):
        source, target, _ = self._shuffle("reorder")
        before = parse_pddl(_read_text(os.path.join(source, "problem.pddl")))
        after = parse_pddl(_read_text(os.path.join(target, "problem.pddl")))
        before_objects = _split_typed_objects(_section(before, ":objects")[1:])
        after_objects = _split_typed_objects(_section(after, ":objects")[1:])
        self.assertEqual(sorted(before_objects), sorted(after_objects))
        self.assertNotEqual(before_objects, after_objects)

        before_init = _section(before, ":init")[1:]
        after_init = _section(after, ":init")[1:]
        self.assertNotEqual(before_init, after_init)

    def test_non_pddl_artifacts_are_copied_verbatim(self):
        source, target, _ = self._shuffle("copy")
        for name in ("gold_plan.txt", "expander_result.json"):
            source_path = os.path.join(source, name)
            if not os.path.exists(source_path):
                continue
            self.assertEqual(
                _read_bytes(source_path),
                _read_bytes(os.path.join(target, name)),
                name,
            )

    def test_plan_length_is_unchanged(self):
        source, target, _ = self._shuffle("plan")
        with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
            before = [line for line in handle if line.strip()]
        with open(os.path.join(target, "gold_plan.txt"), encoding="utf-8") as handle:
            after = [line for line in handle if line.strip()]
        self.assertEqual(len(before), len(after))

    def test_semantic_mapping_is_order_independent(self):
        source, target, record = self._shuffle("mapping")
        self.assertTrue(record["mapping_stable"])
        pack = load_pack(DEFAULT_PACK_PATH)
        before = build_mapping(
            extract_profile(
                parse_pddl(_read_text(os.path.join(source, "domain.pddl"))),
                parse_pddl(_read_text(os.path.join(source, "problem.pddl"))),
            ),
            pack,
        )
        after = build_mapping(
            extract_profile(
                parse_pddl(_read_text(os.path.join(target, "domain.pddl"))),
                parse_pddl(_read_text(os.path.join(target, "problem.pddl"))),
            ),
            pack,
        )
        self.assertEqual(before.to_dict(), after.to_dict())
        self.assertFalse(
            [name for name in after.objects.values() if name.startswith("unknown_")]
        )

    def test_same_seed_is_deterministic(self):
        source = self._source_copy("determinism")
        first = os.path.join(self.tmp, "out", "det_a")
        second = os.path.join(self.tmp, "out", "det_b")
        for target in (first, second):
            self.assertEqual(
                shuffle_instance(source, target, seed=42, instance_key="same")["status"],
                "ok",
            )
        for name in ("domain.pddl", "problem.pddl"):
            self.assertEqual(
                _read_bytes(os.path.join(first, name)),
                _read_bytes(os.path.join(second, name)),
                name,
            )

    def test_different_seed_changes_problem(self):
        source = self._source_copy("seeds")
        first = os.path.join(self.tmp, "out", "seed_a")
        second = os.path.join(self.tmp, "out", "seed_b")
        shuffle_instance(source, first, seed=1, instance_key="seeds")
        shuffle_instance(source, second, seed=2, instance_key="seeds")
        self.assertNotEqual(
            _read_bytes(os.path.join(first, "problem.pddl")),
            _read_bytes(os.path.join(second, "problem.pddl")),
        )

    def test_instance_key_changes_permutation(self):
        source = self._source_copy("keys")
        first = os.path.join(self.tmp, "out", "key_a")
        second = os.path.join(self.tmp, "out", "key_b")
        shuffle_instance(source, first, seed=42, instance_key="alpha")
        shuffle_instance(source, second, seed=42, instance_key="beta")
        self.assertNotEqual(
            _read_bytes(os.path.join(first, "problem.pddl")),
            _read_bytes(os.path.join(second, "problem.pddl")),
        )

    def test_domain_shuffle_only_touches_domain(self):
        source = self._source_copy("domain")
        plain = os.path.join(self.tmp, "out", "plain")
        shuffled = os.path.join(self.tmp, "out", "domain")
        shuffle_instance(source, plain, seed=42, instance_key="domain")
        record = shuffle_instance(
            source, shuffled, seed=42, instance_key="domain", shuffle_domain=True
        )
        self.assertEqual(record["status"], "ok", record.get("error"))
        self.assertEqual(
            _read_bytes(os.path.join(plain, "problem.pddl")),
            _read_bytes(os.path.join(shuffled, "problem.pddl")),
        )
        self.assertNotEqual(
            _read_bytes(os.path.join(source, "domain.pddl")),
            _read_bytes(os.path.join(shuffled, "domain.pddl")),
        )
        before = structure_signature(
            parse_pddl(_read_text(os.path.join(source, "domain.pddl"))), []
        )
        after = structure_signature(
            parse_pddl(_read_text(os.path.join(shuffled, "domain.pddl"))), []
        )
        self.assertEqual(before, after)

    def test_cache_is_reused(self):
        source = self._source_copy("cache")
        target = os.path.join(self.tmp, "out", "cache")
        self.assertEqual(
            shuffle_instance(source, target, seed=42)["status"], "ok"
        )
        self.assertEqual(
            shuffle_instance(source, target, seed=42)["status"], "cached"
        )


class TreeRunnerTests(ShufflerTestCase):
    def test_tree_run_writes_manifest_and_summary(self):
        if not os.path.isdir(SECOND):
            self.skipTest("second planbench_data family is not available")
        source_root = os.path.join(self.tmp, "tree_src")
        shutil.copytree(SOURCE, os.path.join(source_root, "alpha"))
        shutil.copytree(SECOND, os.path.join(source_root, "beta"))
        target_root = os.path.join(self.tmp, "tree_out")

        summary = shuffle_tree(
            source_root=source_root,
            target_root=target_root,
            seed=42,
            check_mapping=True,
            pack_path=DEFAULT_PACK_PATH,
            progress_every=0,
        )
        self.assertEqual(summary["instances"], 2)
        self.assertEqual(summary["status_counts"], {"ok": 2})
        self.assertEqual(summary["mapping_unstable"], 0)
        self.assertFalse(summary["failures"])

        with open(
            os.path.join(target_root, "shuffle_manifest.csv"), encoding="utf-8"
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({row["target"] for row in rows}, {"alpha", "beta"})
        self.assertTrue(all(row["mapping_stable"] == "True" for row in rows))
        with open(os.path.join(target_root, "shuffle_summary.json"), encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["instances"], 2)

    def test_only_filter_selects_a_subtree(self):
        source_root = os.path.join(self.tmp, "filter_src")
        shutil.copytree(SOURCE, os.path.join(source_root, "keep"))
        shutil.copytree(SOURCE, os.path.join(source_root, "drop"))
        target_root = os.path.join(self.tmp, "filter_out")
        summary = shuffle_tree(
            source_root=source_root,
            target_root=target_root,
            only=["keep"],
            check_mapping=False,
            progress_every=0,
        )
        self.assertEqual(summary["instances"], 1)
        self.assertTrue(os.path.isdir(os.path.join(target_root, "keep")))
        self.assertFalse(os.path.exists(os.path.join(target_root, "drop")))


if __name__ == "__main__":
    unittest.main()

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

from step_generator.downward_utils import run_optimal_planner  # noqa: E402
from step_generator.pddl_expander import PDDLExpander  # noqa: E402
from pddl_parser import parse_pddl, unparse_pddl  # noqa: E402
from step_generator.semantic_mapper import (  # noqa: E402
    DEFAULT_PACK_PATH,
    build_mapping,
    extract_profile,
    load_pack,
)
from step_generator.shuffler import (  # noqa: E402
    _section,
    _split_typed_objects,
    shuffle_in_place,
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
SUBOPTIMAL = os.path.join(
    ROOT, "data", "planbench_data_suboptimal",
    "experiment_scenarios_3_phases", "20_actions_in_phase",
    "linear_without_semantic", "branches_5",
)
DOWNWARD_DIR = os.path.join(ROOT, "downward")
PLANNER_AVAILABLE = (
    os.path.isfile(os.path.join(DOWNWARD_DIR, "fast-downward.py"))
    and os.path.isdir(os.path.join(DOWNWARD_DIR, "builds", "release"))
)
EXPANDER_TARGETS = {"add_actions": 15, "add_types": 7, "add_predicates": 8}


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

    def test_objects_of_one_type_share_a_line(self):
        _, target, _ = self._shuffle("grouped")
        text = _read_text(os.path.join(target, "problem.pddl"))
        section = text.split("(:objects", 1)[1].split(")", 1)[0]
        lines = [line.strip() for line in section.splitlines() if line.strip()]

        types = []
        multi_object_groups = []
        for line in lines:
            names, separator, type_name = line.rpartition(" - ")
            self.assertTrue(separator, f"object line without a type: {line!r}")
            objects = names.split()
            self.assertTrue(objects, f"object line without names: {line!r}")
            types.append(type_name)
            if len(objects) > 1:
                multi_object_groups.append((type_name, len(objects)))

        # One declaration line per type, not one line per object.
        self.assertEqual(len(types), len(set(types)), types)
        self.assertTrue(
            multi_object_groups,
            "expected at least one type to group several objects on one line",
        )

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

    def test_cache_is_seed_aware(self):
        source = self._source_copy("cache_seed")
        target = os.path.join(self.tmp, "out", "cache_seed")
        fresh = os.path.join(self.tmp, "out", "cache_seed_fresh")
        self.assertEqual(
            shuffle_instance(
                source, target, seed=42, instance_key="cache_seed"
            )["status"],
            "ok",
        )
        self.assertEqual(
            shuffle_instance(
                source, fresh, seed=7, instance_key="cache_seed"
            )["status"],
            "ok",
        )
        record = shuffle_instance(
            source, target, seed=7, instance_key="cache_seed"
        )
        # A different seed must not be served from the seed=42 cache.
        self.assertEqual(record["status"], "ok")
        self.assertEqual(
            _read_bytes(os.path.join(target, "problem.pddl")),
            _read_bytes(os.path.join(fresh, "problem.pddl")),
        )

    def test_shuffle_is_independent_of_input_order(self):
        first_source = self._source_copy("order_a")
        second_source = os.path.join(self.tmp, "src", "order_b")
        shutil.copytree(first_source, second_source)

        problem_path = os.path.join(second_source, "problem.pddl")
        ast = parse_pddl(_read_text(problem_path))
        init = _section(ast, ":init")
        init[1:] = list(reversed(init[1:]))
        with open(problem_path, "w", encoding="utf-8") as handle:
            handle.write(unparse_pddl(ast))

        first = os.path.join(self.tmp, "out", "order_a")
        second = os.path.join(self.tmp, "out", "order_b")
        shuffle_instance(
            first_source, first, seed=42, instance_key="order"
        )
        shuffle_instance(
            second_source, second, seed=42, instance_key="order"
        )
        self.assertEqual(
            _read_bytes(os.path.join(first, "problem.pddl")),
            _read_bytes(os.path.join(second, "problem.pddl")),
        )

    def test_marker_records_seed_and_instance_key(self):
        _, target, _ = self._shuffle("marker")
        with open(
            os.path.join(target, "shuffle.json"), encoding="utf-8"
        ) as handle:
            marker = json.load(handle)
        self.assertEqual(marker["seed"], 42)
        self.assertEqual(marker["instance_key"], "marker")
        self.assertEqual(marker["status"], "ok")


SYNTHETIC_DOMAIN = """(define (domain d)
  (:requirements :typing)
  (:types task mode)
  (:predicates
    (next_task ?a - task ?b - task)
    (transition_mode ?a - task ?b - task ?m - mode)
    (flag ?a - task))
)
"""


def _synthetic_problem(tasks=20, modes=10):
    objects = " ".join(f"a{i}" for i in range(tasks))
    mode_objects = " ".join(f"mode_{i}" for i in range(modes))
    next_facts = "\n    ".join(
        f"(next_task a{i} a{i + 1})" for i in range(tasks - 1)
    )
    flag_facts = "\n    ".join(f"(flag a{i})" for i in range(tasks))
    mode_facts = "\n    ".join(
        f"(transition_mode a{i} a{i + 1} mode_{i})" for i in range(modes)
    )
    return (
        "(define (problem p)\n"
        "  (:domain d)\n"
        f"  (:objects {objects} - task {mode_objects} - mode)\n"
        "  (:init\n"
        f"    {next_facts}\n"
        f"    {flag_facts}\n"
        f"    {mode_facts})\n"
        "  (:goal (and (next_task a0 a1)))\n"
        ")\n"
    )


class InPlaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="shuffler_in_place_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.domain = os.path.join(self.tmp, "domain.pddl")
        self.problem = os.path.join(self.tmp, "problem.pddl")
        with open(self.domain, "w", encoding="utf-8") as handle:
            handle.write(SYNTHETIC_DOMAIN)
        with open(self.problem, "w", encoding="utf-8") as handle:
            handle.write(_synthetic_problem())

    def test_transition_mode_facts_are_mixed_into_init(self):
        before = structure_signature(
            parse_pddl(_read_text(self.domain)),
            parse_pddl(_read_text(self.problem)),
        )
        record = shuffle_in_place(
            self.tmp, seed=42, instance_key="demo", check_mapping=False
        )
        self.assertEqual(record["status"], "ok", record.get("error"))

        after_ast = parse_pddl(_read_text(self.problem))
        after = structure_signature(parse_pddl(_read_text(self.domain)), after_ast)
        self.assertEqual(before, after)

        facts = _section(after_ast, ":init")[1:]
        heads = [fact[0] for fact in facts]
        first_mode = heads.index("transition_mode")
        # The expander appends every transition_mode fact as one trailing
        # block; after shuffling at least one other fact must follow the first
        # transition_mode fact.
        self.assertIn("next_task", heads[first_mode + 1:])
        self.assertIn("flag", heads[first_mode + 1:])

    def test_in_place_keeps_domain_bytes_when_not_shuffling_domain(self):
        with open(self.domain, "rb") as handle:
            domain_before = handle.read()
        with open(self.problem, "rb") as handle:
            problem_before = handle.read()
        record = shuffle_in_place(
            self.tmp, seed=42, instance_key="demo", check_mapping=False
        )
        self.assertEqual(record["status"], "ok", record.get("error"))
        with open(self.domain, "rb") as handle:
            self.assertEqual(domain_before, handle.read())
        with open(self.problem, "rb") as handle:
            self.assertNotEqual(problem_before, handle.read())

    def test_in_place_is_idempotent_for_the_same_seed(self):
        first = shuffle_in_place(
            self.tmp, seed=42, instance_key="demo", check_mapping=False
        )
        self.assertEqual(first["status"], "ok", first.get("error"))
        once = _read_bytes(self.problem)

        second = shuffle_in_place(
            self.tmp, seed=42, instance_key="demo", check_mapping=False
        )
        self.assertEqual(second["status"], "ok", second.get("error"))
        self.assertEqual(once, _read_bytes(self.problem))

    def test_in_place_with_a_new_seed_matches_a_fresh_shuffle(self):
        source = tempfile.mkdtemp(prefix="shuffler_fresh_source_")
        self.addCleanup(shutil.rmtree, source, True)
        shutil.copy2(self.domain, os.path.join(source, "domain.pddl"))
        shutil.copy2(self.problem, os.path.join(source, "problem.pddl"))

        shuffle_in_place(
            self.tmp, seed=42, instance_key="demo", check_mapping=False
        )
        shuffle_in_place(
            self.tmp, seed=7, instance_key="demo", check_mapping=False
        )

        fresh = tempfile.mkdtemp(prefix="shuffler_fresh_target_")
        self.addCleanup(shutil.rmtree, fresh, True)
        shuffle_instance(
            source, fresh, seed=7, instance_key="demo", check_mapping=False
        )
        self.assertEqual(
            _read_bytes(self.problem),
            _read_bytes(os.path.join(fresh, "problem.pddl")),
        )


@unittest.skipUnless(
    PLANNER_AVAILABLE, "Fast Downward build is not available"
)
class PlannerEquivalenceTests(ShufflerTestCase):
    """Re-solve the task after shuffling and compare the optimal plan length.

    PDDL makes ``:objects`` / ``:init`` order irrelevant, so the optimal plan
    length must not change.  These tests use the real planner instead of the
    mocked wrapper used by ``test_downward_utils``.
    """

    def _optimal_steps(self, directory, tag):
        result = run_optimal_planner(
            os.path.join(directory, "domain.pddl"),
            os.path.join(directory, "problem.pddl"),
            plan_file=os.path.join(self.tmp, f"sas_plan_{tag}"),
            planner_dir=DOWNWARD_DIR,
            timeout=120,
        )
        self.assertTrue(
            result.get("success"),
            f"{tag}: {result.get('stderr') or result.get('stdout')}",
        )
        steps = int(result.get("steps") or 0)
        self.assertGreater(steps, 0, tag)
        return steps

    def _expanded_instance(self, source_dir, label):
        if not os.path.isdir(source_dir):
            self.skipTest(f"{source_dir} is not available")
        expander = PDDLExpander(
            parse_pddl(_read_text(os.path.join(source_dir, "domain.pddl"))),
            parse_pddl(_read_text(os.path.join(source_dir, "problem.pddl"))),
            EXPANDER_TARGETS,
            main_seed=42,
        )
        expander.process()
        instance = os.path.join(self.tmp, "expanded", label)
        os.makedirs(instance, exist_ok=True)
        with open(
            os.path.join(instance, "domain.pddl"), "w", encoding="utf-8"
        ) as handle:
            handle.write(unparse_pddl(expander.domain))
        with open(
            os.path.join(instance, "problem.pddl"), "w", encoding="utf-8"
        ) as handle:
            handle.write(unparse_pddl(expander.problem))
        return instance

    def test_planner_optimal_length_survives_copy_shuffle(self):
        source, target, record = self._shuffle("planner_copy")
        self.assertTrue(record["mapping_stable"])
        self.assertEqual(
            self._optimal_steps(source, "copy_before"),
            self._optimal_steps(target, "copy_after"),
        )

    def test_planner_optimal_length_survives_post_expansion_shuffle(self):
        for label, source_dir in (("base", SOURCE), ("suboptimal", SUBOPTIMAL)):
            with self.subTest(source=label):
                instance = self._expanded_instance(source_dir, label)
                self.assertIn(
                    "transition_mode",
                    _read_text(os.path.join(instance, "problem.pddl")),
                )
                self.assertIn(
                    "ext_pred_",
                    _read_text(os.path.join(instance, "domain.pddl")),
                )

                before = self._optimal_steps(instance, f"{label}_before")
                record = shuffle_in_place(
                    instance,
                    seed=42,
                    instance_key=label,
                    check_mapping=False,
                )
                self.assertEqual(record["status"], "ok", record.get("error"))
                after = self._optimal_steps(instance, f"{label}_after")
                self.assertEqual(before, after, label)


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

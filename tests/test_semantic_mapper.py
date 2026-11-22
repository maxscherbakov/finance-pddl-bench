"""Tests for the static semantic grounding stage.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pddl_parser import parse_pddl, unparse_pddl
from step_generator.semantic_mapper import (
    DEFAULT_PACK_PATH,
    MAX_NAME_LEN,
    Mapping,
    apply_mapping,
    build_mapping,
    case_qualifier,
    extract_profile,
    load_pack,
    parse_typed_items,
    build_typed_tokens,
    rename_plan,
    validate_pack,
)
from step_generator.semantic_validate import (
    count_plan_steps,
    validate_instance,
    write_artifacts,
)


DATA = os.path.join(ROOT, "data", "planbench_data")
ABSTRACT = os.path.join(ROOT, "output", "abstract")

FAMILY_DIRS = [
    os.path.join(DATA, "experiment_scenarios_3_phases", "20_actions_in_phase",
                 "chain_low", "branches_10"),
    os.path.join(DATA, "experiment_scenarios_3_phases", "20_actions_in_phase",
                 "linear_without_semantic", "branches_5"),
    os.path.join(DATA, "experiment_producer_consumer", "branches_2_cycles_2"),
    os.path.join(DATA, "experiment_cycles_linear", "branches_5_cyclic_battery_low"),
    os.path.join(DATA, "experiment_cycles_linear", "branches_5_cyclic_loc_low"),
    os.path.join(DATA, "experiment_graph", "depth_3", "node_branches_3"),
]


def _load_folder(folder):
    with open(os.path.join(folder, "domain.pddl"), "r", encoding="utf-8") as handle:
        domain = parse_pddl(handle.read())
    with open(os.path.join(folder, "problem.pddl"), "r", encoding="utf-8") as handle:
        problem = parse_pddl(handle.read())
    plan_path = os.path.join(folder, "gold_plan.txt")
    plan = ""
    if os.path.exists(plan_path):
        with open(plan_path, "r", encoding="utf-8") as handle:
            plan = handle.read()
    return domain, problem, plan


def _process(folder, output_dir, pack):
    domain, problem, plan = _load_folder(folder)
    profile = extract_profile(domain, problem)
    mapping = build_mapping(profile, pack)
    themed_domain, themed_problem = apply_mapping(domain, problem, mapping)
    themed_plan, plan_report = rename_plan(plan, mapping) if plan else ("", None)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "domain.pddl"), "w", encoding="utf-8") as handle:
        handle.write(unparse_pddl(themed_domain))
    with open(os.path.join(output_dir, "problem.pddl"), "w", encoding="utf-8") as handle:
        handle.write(unparse_pddl(themed_problem))
    with open(os.path.join(output_dir, "gold_plan.txt"), "w", encoding="utf-8") as handle:
        handle.write(themed_plan)

    plan_path = os.path.join(folder, "gold_plan.txt")
    report = validate_instance(
        os.path.join(folder, "domain.pddl"),
        os.path.join(folder, "problem.pddl"),
        plan_path if os.path.exists(plan_path) else None,
        output_dir,
        mapping,
        pack=pack,
        plan_report=plan_report,
    )
    write_artifacts(output_dir, mapping, report, instance_id=os.path.basename(output_dir))
    return mapping, report


class TypedListTests(unittest.TestCase):
    def test_typed_list_roundtrip(self):
        cases = [
            ["phase", "task"],
            ["a", "b", "-", "t", "c", "d", "e", "-", "u", "f"],
            ["phase_1", "phase_2", "-", "phase",
             "phase_1_branch_1_task_end", "-", "task"],
            [],
        ]
        for tokens in cases:
            items = parse_typed_items(tokens)
            rebuilt = build_typed_tokens(items)
            self.assertEqual(parse_typed_items(rebuilt), items, tokens)


class ProfileTests(unittest.TestCase):
    def test_profile_all_families(self):
        pack = load_pack()
        for folder in FAMILY_DIRS:
            with self.subTest(folder=os.path.relpath(folder, ROOT)):
                self.assertTrue(os.path.isdir(folder), folder)
                domain, problem, plan = _load_folder(folder)
                profile = extract_profile(domain, problem)
                self.assertTrue(profile.domain_name)
                self.assertTrue(profile.problem_name)
                self.assertTrue(profile.predicates)
                self.assertTrue(profile.actions)
                self.assertTrue(plan)

                mapping = build_mapping(profile, pack)
                self.assertEqual(mapping.fallbacks, [])

                names = []
                for table in (
                    mapping.types, mapping.predicates, mapping.actions,
                    mapping.constants, mapping.objects,
                ):
                    self.assertEqual(len(table.values()), len(set(table.values())))
                    names.extend(table.values())
                self.assertEqual(len(names), len(set(names)))

                themed_domain, themed_problem = apply_mapping(domain, problem, mapping)
                self.assertEqual(themed_domain[0], "define")
                self.assertEqual(themed_problem[0], "define")

    def test_unknown_symbol_fallback(self):
        pack = load_pack()
        domain = parse_pddl("""
        (define (domain mystery-domain)
          (:requirements :strips :typing)
          (:types task mystery_type)
          (:predicates
            (next_task ?t1 - task ?t2 - task)
            (task_completed ?t - task)
            (mystery_predicate ?x - task))
          (:action mystery_action
            :parameters (?a - task ?b - task)
            :precondition (and (mystery_predicate ?a) (next_task ?a ?b))
            :effect (task_completed ?b)))
        """)
        problem = parse_pddl("""
        (define (problem mystery-problem)
          (:domain mystery-domain)
          (:objects t1 t2 - task)
          (:init (mystery_predicate t1) (next_task t1 t2))
          (:goal (task_completed t2)))
        """)
        profile = extract_profile(domain, problem)
        mapping = build_mapping(profile, pack)
        self.assertTrue(mapping.fallbacks)
        categories = {fallback["category"] for fallback in mapping.fallbacks}
        self.assertTrue({"type", "predicate", "action"} <= categories)
        for fallback in mapping.fallbacks:
            assigned = fallback["assigned"]
            self.assertTrue(assigned.startswith("unknown_"))
            self.assertRegex(assigned, r"^[a-z_][a-z0-9_]*$")


class NamingTests(unittest.TestCase):
    def setUp(self):
        self.pack = load_pack()

    def test_naming_templates_have_no_structural_indices(self):
        for key, template in self.pack["naming"].items():
            for placeholder in ("{branch}", "{step}", "{number}", "{depth}"):
                self.assertNotIn(placeholder, template, key)

    def test_case_profiles_cover_1024_branches(self):
        profiles = {case_qualifier(self.pack, branch) for branch in range(1, 1025)}
        self.assertEqual(len(profiles), 1024)

    def test_task_names_are_digit_free_and_bounded(self):
        for folder in FAMILY_DIRS:
            with self.subTest(folder=os.path.relpath(folder, ROOT)):
                domain, problem, _ = _load_folder(folder)
                mapping = build_mapping(extract_profile(domain, problem), self.pack)
                for source, target in mapping.objects.items():
                    self.assertIsNone(
                        re.search(r"\d", target),
                        f"{source} -> {target} still contains a structural index",
                    )
                    self.assertLessEqual(len(target), MAX_NAME_LEN, target)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.pack = load_pack()

    def test_no_leaks_combo_max(self):
        folder = os.path.join(ABSTRACT, "combo_max")
        if not os.path.isdir(folder):
            self.skipTest("output/abstract/combo_max is not available")
        with tempfile.TemporaryDirectory() as tmp:
            mapping, report = _process(folder, tmp, self.pack)
            self.assertEqual(report["status"], "ok", report)
            self.assertEqual(report["checks"]["V4_no_leaks"]["details"]["leaks"], [])

    def test_injective(self):
        candidates = [
            os.path.join(DATA, "experiment_scenarios_3_phases", "60_actions_in_phase",
                         "bottleneck_medium", "branches_10"),
            os.path.join(DATA, "experiment_scenarios_3_phases", "60_actions_in_phase",
                         "mesh_high_without_semantic", "branches_20"),
        ]
        for folder in candidates:
            if not os.path.isdir(folder):
                continue
            with self.subTest(folder=os.path.relpath(folder, ROOT)):
                domain, problem, _ = _load_folder(folder)
                mapping = build_mapping(extract_profile(domain, problem), self.pack)
                values = list(mapping.objects.values())
                self.assertEqual(len(values), len(set(values)))
                self.assertEqual(mapping.fallbacks, [])

    def test_structural_equivalence(self):
        folders = [os.path.join(ABSTRACT, "combo_max")] + FAMILY_DIRS[:3]
        for folder in folders:
            if not os.path.isdir(folder):
                continue
            with self.subTest(folder=os.path.relpath(folder, ROOT)):
                with tempfile.TemporaryDirectory() as tmp:
                    _, report = _process(folder, tmp, self.pack)
                    self.assertEqual(
                        report["checks"]["V5_equivalence"]["status"], "ok", report
                    )

    def test_plan_length(self):
        for folder in FAMILY_DIRS:
            with self.subTest(folder=os.path.relpath(folder, ROOT)):
                _, _, plan = _load_folder(folder)
                domain, problem, _ = _load_folder(folder)
                mapping = build_mapping(extract_profile(domain, problem), self.pack)
                themed_plan, plan_report = rename_plan(plan, mapping)
                self.assertEqual(count_plan_steps(plan), count_plan_steps(themed_plan))
                self.assertEqual(plan_report["unmapped_actions"], [])
                self.assertEqual(plan_report["unmapped_objects"], [])

    def test_planner_length_mismatch_is_not_fatal(self):
        from unittest.mock import patch

        folder = FAMILY_DIRS[0]
        domain, problem, plan = _load_folder(folder)
        mapping = build_mapping(extract_profile(domain, problem), self.pack)
        themed_domain, themed_problem = apply_mapping(domain, problem, mapping)
        themed_plan, plan_report = rename_plan(plan, mapping)

        with tempfile.TemporaryDirectory() as tmp:
            for name, ast in (
                ("domain.pddl", themed_domain),
                ("problem.pddl", themed_problem),
            ):
                with open(os.path.join(tmp, name), "w", encoding="utf-8") as handle:
                    handle.write(unparse_pddl(ast))
            with open(os.path.join(tmp, "gold_plan.txt"), "w", encoding="utf-8") as handle:
                handle.write(themed_plan)

            fake = {"success": True, "steps": count_plan_steps(plan) + 1, "timeout": False}
            with patch(
                "step_generator.downward_utils.run_fast_downward",
                return_value=fake,
            ):
                report = validate_instance(
                    os.path.join(folder, "domain.pddl"),
                    os.path.join(folder, "problem.pddl"),
                    os.path.join(folder, "gold_plan.txt"),
                    tmp,
                    mapping,
                    pack=self.pack,
                    verify_planner=True,
                    plan_report=plan_report,
                )

        v6 = report["checks"]["V6_plan"]
        self.assertEqual(report["status"], "ok", report)
        self.assertEqual(v6["status"], "ok")
        self.assertTrue(v6["details"]["planner_length_mismatch"])

    def test_determinism(self):
        folder = FAMILY_DIRS[0]
        domain, problem, plan = _load_folder(folder)
        profile = extract_profile(domain, problem)
        first = build_mapping(profile, self.pack)
        second = build_mapping(profile, self.pack)
        self.assertEqual(first.to_dict("x"), second.to_dict("x"))

        themed_first = unparse_pddl(apply_mapping(domain, problem, first)[0])
        themed_second = unparse_pddl(apply_mapping(domain, problem, second)[0])
        self.assertEqual(themed_first, themed_second)

    def test_pack_schema(self):
        self.assertEqual(validate_pack(self.pack), [])
        self.assertTrue(os.path.exists(DEFAULT_PACK_PATH))


class RunnerTests(unittest.TestCase):
    def test_runner_manifest_and_resume(self):
        from step_generator.semantic_mapper import main

        with tempfile.TemporaryDirectory() as tmp:
            abstract_root = os.path.join(tmp, "abstract")
            output_root = os.path.join(tmp, "semantic")
            for index, folder in enumerate(FAMILY_DIRS[:2]):
                target = os.path.join(abstract_root, "family", f"case_{index}")
                os.makedirs(target)
                for filename in ("domain.pddl", "problem.pddl", "gold_plan.txt"):
                    shutil.copy(os.path.join(folder, filename),
                                os.path.join(target, filename))

            self.assertEqual(main([
                "--abstract-root", abstract_root,
                "--output-root", output_root,
                "--workers", "2",
                "--verify-planner", "none",
            ]), 0)
            manifest = os.path.join(output_root, "manifest.csv")
            self.assertTrue(os.path.exists(manifest))
            with open(manifest, "r", encoding="utf-8") as handle:
                lines = [line for line in handle.read().splitlines() if line]
            self.assertEqual(len(lines), 3)
            self.assertIn("ok", lines[1])

            # Resume: second call must succeed and keep the same manifest.
            self.assertEqual(main([
                "--abstract-root", abstract_root,
                "--output-root", output_root,
                "--workers", "1",
                "--verify-planner", "none",
            ]), 0)
            with open(manifest, "r", encoding="utf-8") as handle:
                lines_after = [line for line in handle.read().splitlines() if line]
            self.assertEqual(lines, lines_after)


if __name__ == "__main__":
    unittest.main()

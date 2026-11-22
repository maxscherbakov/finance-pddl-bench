"""Tests for the proven-optimal fallback of the two cyclic topologies."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import step_generator.pddl_expander as pddl_expander  # noqa: E402
from step_generator.cyclic_utils import (  # noqa: E402
    battery_lower_bound,
    location_lower_bound,
    lower_bound,
    parse_plan_text,
    source_optimal_plan,
    transform_source_plan,
    validate_plan,
)
from step_generator.pddl_expander import PDDLExpander, process_task_folder  # noqa: E402
from pddl_parser import parse_pddl  # noqa: E402


CASES = (
    (
        "battery",
        "experiment_cycles_linear/branches_20_cyclic_battery_low",
        {"planbench_data": 299, "planbench_data_suboptimal": 239,
         "planbench_data_suboptimal_config_3_2_3_4": 299},
    ),
    (
        "location",
        "experiment_cycles_linear/branches_20_cyclic_loc_high",
        {"planbench_data": 202, "planbench_data_suboptimal": 162,
         "planbench_data_suboptimal_config_3_2_3_4": 202},
    ),
)


def _load(root: str, rel_path: str):
    source = os.path.join(ROOT, "data", root, rel_path)
    with open(os.path.join(source, "domain.pddl"), encoding="utf-8") as handle:
        domain_ast = parse_pddl(handle.read())
    with open(os.path.join(source, "problem.pddl"), encoding="utf-8") as handle:
        problem_ast = parse_pddl(handle.read())
    return source, domain_ast, problem_ast


def _expand(domain_ast, problem_ast, actions, types, predicates):
    expander = PDDLExpander(
        domain_ast,
        problem_ast,
        {
            "add_actions": actions,
            "add_types": types,
            "add_predicates": predicates,
        },
        main_seed=42,
    )
    return expander.process()


class LowerBoundTests(unittest.TestCase):
    def test_overlapping_goal_paths_make_the_bound_unsound(self):
        """A merge in the task graph must yield no bound, not a wrong one."""
        problem_ast = [
            [
                ':init',
                ['task_completed', 'a'],
                ['next_task', 'a', 'b'],
                ['next_task', 'b', 'c'],
                ['next_task', 'b', 'd'],
            ],
            [
                ':goal',
                ['and', ['task_completed', 'c'], ['task_completed', 'd']],
            ],
        ]
        self.assertIsNone(battery_lower_bound([], problem_ast))
        self.assertIsNone(location_lower_bound([], problem_ast))

    def test_lower_bound_and_source_plan_match_for_every_variant(self):
        for kind, rel_path, expected in CASES:
            for root, expected_steps in expected.items():
                with self.subTest(kind=kind, root=root):
                    source, domain_ast, problem_ast = _load(root, rel_path)
                    for values in ((0, 0, 0), (15, 7, 8)):
                        new_domain, new_problem = _expand(
                            domain_ast, problem_ast, *values
                        )
                        self.assertEqual(
                            lower_bound(new_domain, new_problem, kind),
                            expected_steps,
                        )
                        result = source_optimal_plan(
                            source, new_domain, new_problem, kind
                        )
                        self.assertTrue(result["success"], result["reason"])
                        self.assertEqual(result["steps"], expected_steps)


class PlanRewriteTests(unittest.TestCase):
    def test_clone_rewrite_is_valid_for_expanded_task(self):
        for kind, rel_path, _ in CASES:
            source, domain_ast, problem_ast = _load("planbench_data", rel_path)
            new_domain, new_problem = _expand(
                domain_ast, problem_ast, 15, 7, 8
            )
            with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
                steps = parse_plan_text(handle.read())
            rewritten = transform_source_plan(steps, new_problem)
            self.assertNotEqual(rewritten, steps)
            valid, message = validate_plan(new_domain, new_problem, rewritten)
            self.assertTrue(valid, message)
            self.assertEqual(len(rewritten), len(steps))


class CyclicProcessTests(unittest.TestCase):
    def _run(self, outcome, suffix="a00_t00_p00"):
        source = os.path.join(
            ROOT,
            "data",
            "planbench_data",
            "experiment_cycles_linear",
            "branches_20_cyclic_battery_low",
        )
        with tempfile.TemporaryDirectory(prefix="cyclic_test_") as tmp:
            with mock.patch.object(
                pddl_expander, "run_fast_downward", side_effect=outcome
            ):
                result = process_task_folder(
                    input_folder=source,
                    output_folder=tmp,
                    targets={
                        "add_actions": 0,
                        "add_types": 0,
                        "add_predicates": 0,
                    },
                    suffix=suffix,
                    planner_timeout=0,
                    planner_mode="optimal",
                    cyclic_kind="battery",
                )
            plan_path = os.path.join(tmp, suffix, "gold_plan.txt")
            plan_exists = os.path.exists(plan_path)
            plan_steps = 0
            if plan_exists:
                with open(plan_path, encoding="utf-8") as handle:
                    plan_steps = len(parse_plan_text(handle.read()))
        return result, plan_exists, plan_steps

    def test_lama_failure_falls_back_to_source_plan(self):
        def outcome(**_kwargs):
            return {"success": False, "steps": 0, "timeout": False}

        result, exists, steps = self._run(outcome)
        self.assertTrue(result["success"])
        self.assertEqual(result["optimal_proof"], "source-lower-bound")
        self.assertEqual(result["steps"], 299)
        self.assertEqual(steps, 299)
        self.assertTrue(exists)

    def test_lama_optimal_plan_is_kept(self):
        source = os.path.join(
            ROOT,
            "data",
            "planbench_data",
            "experiment_cycles_linear",
            "branches_20_cyclic_battery_low",
        )
        with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
            source_text = handle.read()

        def outcome(domain_file, problem_file, plan_file, **_kwargs):
            with open(plan_file, "w", encoding="utf-8") as handle:
                handle.write(source_text)
            return {
                "success": True,
                "steps": 299,
                "plan_content": source_text,
                "timeout": False,
                "fallback_used": False,
                "returncode": 0,
            }

        result, exists, steps = self._run(outcome)
        self.assertTrue(result["success"])
        self.assertEqual(result["optimal_proof"], "lama-lower-bound")
        self.assertFalse(result["fallback_used"])
        self.assertEqual(steps, 299)
        self.assertTrue(exists)

    def test_non_optimal_lama_plan_is_replaced(self):
        def outcome(**_kwargs):
            return {
                "success": True,
                "steps": 301,
                "plan_content": "",
                "timeout": False,
                "fallback_used": False,
                "returncode": 0,
            }

        result, exists, steps = self._run(outcome)
        self.assertTrue(result["success"])
        self.assertEqual(result["optimal_proof"], "source-lower-bound")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(steps, 299)
        self.assertTrue(exists)


if __name__ == "__main__":
    unittest.main()

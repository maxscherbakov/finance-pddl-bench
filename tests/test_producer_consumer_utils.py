"""Tests for the structural optimizer of the ``producer_consumer`` topology."""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import step_generator.pddl_expander as pddl_expander  # noqa: E402
from step_generator.cyclic_utils import parse_plan_text  # noqa: E402
from step_generator.pddl_expander import PDDLExpander, process_task_folder  # noqa: E402
from pddl_parser import parse_pddl  # noqa: E402
from step_generator.producer_consumer_utils import (  # noqa: E402
    StructureError,
    optimal_plan,
    rewrite_source_plan,
    validate_plan,
)

REL_PATH = "experiment_producer_consumer/branches_5_cycles_3"
EXPECTED = {
    "planbench_data": 90,
    "planbench_data_shuffled": 90,
    "planbench_data_suboptimal": 65,
    "planbench_data_suboptimal_config_3_2_3_4": 90,
}
CONFIGS = [
    (actions, types, predicates)
    for actions in (0, 5, 15)
    for types in (0, 3, 7)
    for predicates in (0, 4, 8)
]


def _load(root: str):
    source = os.path.join(ROOT, "data", root, REL_PATH)
    with open(os.path.join(source, "domain.pddl"), encoding="utf-8") as handle:
        domain_ast = parse_pddl(handle.read())
    with open(os.path.join(source, "problem.pddl"), encoding="utf-8") as handle:
        problem_ast = parse_pddl(handle.read())
    return source, domain_ast, problem_ast


def _expand(domain_ast, problem_ast, actions, types, predicates):
    expander = PDDLExpander(
        copy.deepcopy(domain_ast),
        copy.deepcopy(problem_ast),
        {
            "add_actions": actions,
            "add_types": types,
            "add_predicates": predicates,
        },
        main_seed=42,
    )
    return expander.process()


def _init_section(problem_ast):
    return next(section for section in problem_ast if section[0] == ":init")


class StructuralOptimalityTests(unittest.TestCase):
    def test_every_variant_and_config_is_proven_optimal(self):
        for root, expected in EXPECTED.items():
            _, domain_ast, problem_ast = _load(root)
            for actions, types, predicates in CONFIGS:
                with self.subTest(root=root, actions=actions, types=types,
                                  predicates=predicates):
                    new_domain, new_problem = _expand(
                        domain_ast, problem_ast, actions, types, predicates
                    )
                    result = optimal_plan(new_domain, new_problem)
                    self.assertTrue(result["success"], result.get("reason"))
                    self.assertEqual(result["lower_bound"], expected)
                    self.assertEqual(result["steps"], expected)
                    self.assertEqual(
                        len(parse_plan_text(result["plan_content"])), expected
                    )
                    self.assertEqual(
                        result["main_steps"] + result["worker_steps"], expected
                    )

    def test_simulator_rejects_an_invalid_plan(self):
        _, domain_ast, problem_ast = _load("planbench_data")
        new_domain, new_problem = _expand(domain_ast, problem_ast, 15, 7, 8)
        valid, _ = validate_plan(new_domain, new_problem, [])
        self.assertFalse(valid)


class SourcePlanRewriteTests(unittest.TestCase):
    def test_rewritten_source_plan_matches_the_bound(self):
        for root, expected in EXPECTED.items():
            source, domain_ast, problem_ast = _load(root)
            new_domain, new_problem = _expand(domain_ast, problem_ast, 15, 7, 8)
            bound = optimal_plan(new_domain, new_problem)["lower_bound"]
            result = rewrite_source_plan(source, new_domain, new_problem, bound)
            self.assertTrue(result["success"], result["reason"])
            self.assertEqual(result["steps"], expected)
            steps = parse_plan_text(result["plan_content"])
            valid, message = validate_plan(new_domain, new_problem, steps)
            self.assertTrue(valid, message)


class StructureRejectionTests(unittest.TestCase):
    def _expanded_base(self):
        _, domain_ast, problem_ast = _load("planbench_data")
        return _expand(domain_ast, problem_ast, 0, 0, 0)

    def test_missing_branch_start_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        init = _init_section(problem_ast)
        init.remove(["task_completed", "worker_1_step_0"])
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_cross_branch_membership_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        init = _init_section(problem_ast)
        init.append(["belongs_to_branch", "worker_2_step_3", "worker_1_step_5"])
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_cross_branch_edge_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        init = _init_section(problem_ast)
        init.append(["next_task", "worker_1_step_2", "worker_2_step_3"])
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_extra_goal_atom_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        goal = next(section for section in problem_ast if section[0] == ":goal")
        goal[1].append(["task_completed", "worker_1_step_5"])
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_second_leaf_in_one_branch_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        init = _init_section(problem_ast)
        init.append(["belongs_to_branch", "worker_1_step_7", "worker_1_step_6"])
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_reset_effect_schema_is_enforced(self):
        domain_ast, problem_ast = self._expanded_base()
        action = next(
            section
            for section in domain_ast
            if section[0] == ":action" and section[1] == "execute_main_and_reset"
        )
        action[action.index(":effect") + 1] = [
            "and",
            ["task_completed", "?m_next"],
        ]
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)

    def test_unrelated_action_completing_tasks_is_rejected(self):
        domain_ast, problem_ast = self._expanded_base()
        domain_ast.append(
            [
                ":action",
                "teleport",
                ":parameters",
                [],
                ":precondition",
                ["and"],
                ":effect",
                ["and", ["task_completed", "main_step_15"]],
            ]
        )
        with self.assertRaises(StructureError):
            optimal_plan(domain_ast, problem_ast)


class ProducerProcessTests(unittest.TestCase):
    def _run(self, root, **patches):
        source = os.path.join(ROOT, "data", root, REL_PATH)
        managers = [
            mock.patch.object(pddl_expander, name, **kwargs)
            for name, kwargs in patches.items()
        ]
        for manager in managers:
            manager.start()
        try:
            with tempfile.TemporaryDirectory(prefix="producer_test_") as tmp:
                result = process_task_folder(
                    input_folder=source,
                    output_folder=tmp,
                    targets={
                        "add_actions": 15,
                        "add_types": 7,
                        "add_predicates": 8,
                    },
                    suffix="a15_t07_p08",
                    planner_timeout=0,
                    planner_mode="optimal",
                    producer_kind="producer_consumer",
                )
                plan_path = os.path.join(tmp, "a15_t07_p08", "gold_plan.txt")
                exists = os.path.exists(plan_path)
                steps = 0
                if exists:
                    with open(plan_path, encoding="utf-8") as handle:
                        steps = len(parse_plan_text(handle.read()))
                return result, exists, steps
        finally:
            for manager in reversed(managers):
                manager.stop()

    def test_structural_plan_is_written_without_a_planner(self):
        for root, expected in EXPECTED.items():
            with self.subTest(root=root):
                result, exists, steps = self._run(
                    root,
                    run_fast_downward={
                        "side_effect": AssertionError("planner must not run")
                    },
                )
                self.assertTrue(result["success"], result.get("error"))
                self.assertEqual(
                    result["optimal_proof"], "producer-consumer-shortest-path"
                )
                self.assertEqual(result["steps"], expected)
                self.assertEqual(result["lower_bound"], expected)
                self.assertEqual(
                    result["main_steps"] + result["worker_steps"], expected
                )
                self.assertTrue(exists)
                self.assertEqual(steps, expected)

    def _source_steps(self, root):
        source, _, _ = _load(root)
        with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
            return len(parse_plan_text(handle.read()))

    def test_lama_plan_matching_the_bound_is_kept(self):
        source_text, _, _ = _load("planbench_data")
        with open(os.path.join(source_text, "gold_plan.txt"), encoding="utf-8") as handle:
            plan_content = handle.read()
        steps = len(parse_plan_text(plan_content))

        def outcome(domain_file, problem_file, plan_file, **_kwargs):
            with open(plan_file, "w", encoding="utf-8") as handle:
                handle.write(plan_content)
            return {
                "success": True,
                "steps": steps,
                "plan_content": plan_content,
                "timeout": False,
                "fallback_used": False,
                "returncode": 0,
            }

        result, exists, written = self._run(
            "planbench_data",
            producer_consumer_plan={
                "return_value": {
                    "success": False,
                    "lower_bound": steps,
                    "reason": "forced structural failure",
                }
            },
            run_fast_downward={"side_effect": outcome},
        )
        self.assertTrue(result["success"], result.get("error"))
        self.assertEqual(result["optimal_proof"], "lama-lower-bound")
        self.assertEqual(result["steps"], steps)
        self.assertTrue(result["fallback_used"])
        self.assertTrue(exists)
        self.assertEqual(written, steps)

    def test_non_optimal_lama_falls_back_to_the_source_plan(self):
        source, _, _ = _load("planbench_data")
        with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
            plan_content = handle.read()
        expected = len(parse_plan_text(plan_content))

        def outcome(domain_file, problem_file, plan_file, **_kwargs):
            with open(plan_file, "w", encoding="utf-8") as handle:
                handle.write(plan_content)
            return {
                "success": True,
                "steps": expected + 10,
                "plan_content": plan_content,
                "timeout": False,
                "fallback_used": False,
                "returncode": 0,
            }

        result, exists, written = self._run(
            "planbench_data",
            producer_consumer_plan={
                "return_value": {
                    "success": False,
                    "lower_bound": expected,
                    "reason": "forced structural failure",
                }
            },
            run_fast_downward={"side_effect": outcome},
        )
        self.assertTrue(result["success"], result.get("error"))
        self.assertEqual(result["optimal_proof"], "source-lower-bound")
        self.assertEqual(result["steps"], expected)
        self.assertTrue(exists)
        self.assertEqual(written, expected)

    def test_unproven_plan_is_removed(self):
        source, _, _ = _load("planbench_data")
        with open(os.path.join(source, "gold_plan.txt"), encoding="utf-8") as handle:
            plan_content = handle.read()
        expected = len(parse_plan_text(plan_content))

        def outcome(domain_file, problem_file, plan_file, **_kwargs):
            with open(plan_file, "w", encoding="utf-8") as handle:
                handle.write(plan_content)
            return {
                "success": True,
                "steps": expected + 10,
                "plan_content": plan_content,
                "timeout": False,
                "fallback_used": False,
                "returncode": 0,
            }

        result, exists, _ = self._run(
            "planbench_data",
            producer_consumer_plan={
                "return_value": {
                    "success": False,
                    "lower_bound": expected,
                    "reason": "forced structural failure",
                }
            },
            run_fast_downward={"side_effect": outcome},
            rewrite_producer_consumer_source_plan={
                "return_value": {
                    "success": False,
                    "steps": 0,
                    "plan_content": "",
                    "reason": "forced source failure",
                }
            },
        )
        self.assertFalse(result["success"])
        self.assertIn("no proven-optimal plan", result["error"])
        self.assertFalse(exists)


if __name__ == "__main__":
    unittest.main()

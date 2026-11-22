"""Tests for the LLM plan evaluator (``metric_evalutor.py``)."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_evalutor.metric_evalutor import (  # noqa: E402
    PDDLStateSimulatorAdvanced,
    extract_plan_actions,
    parse_action_call,
)

VARIANTS = ["base", "shuffled", "suboptimal", "suboptimal_config_3_2_3_4"]
SMOKE_TASKS = [
    ("linear_20_b5", "a05_t03_p04"),
    ("bottleneck_low_20_b5", "a05_t03_p04"),
    ("producer_consumer_b5_cycles3", "a05_t03_p04"),
]


class PlanParsingTests(unittest.TestCase):
    def test_plan_lines_with_noise(self):
        text = """
        Here is the plan:
        ```pddl
        1. (act a b)
        - (act c d) ; comment
        ```
        (act e f)
        """
        self.assertEqual(
            extract_plan_actions(text),
            ["(act a b)", "(act c d)", "(act e f)"],
        )

    def test_single_action(self):
        self.assertEqual(parse_action_call("(act a b)"), ["act", "a", "b"])
        self.assertIsNone(parse_action_call("no action here"))


class SimulatorTests(unittest.TestCase):
    DOMAIN = """
    (define (domain d)
      (:requirements :typing :adl)
      (:types base - object sub - base)
      (:predicates (p ?x - base) (q ?x - base) (done))
      (:action act
        :parameters (?x - base ?y - base)
        :precondition (and
          (forall (?z - base) (imply (p ?z) (q ?z)))
          (p ?x))
        :effect (and (q ?x) (not (p ?x)) (done))))
    """

    def _problem(self, init):
        return f"""
        (define (problem pr) (:domain d)
          (:objects a b - sub c - base)
          (:init {init})
          (:goal (done)))
        """

    def test_subtypes_are_visible_in_quantified_preconditions(self):
        # ``a`` is a ``sub`` of ``base``; if the simulator forgot supertypes,
        # the universal precondition would become vacuously true.
        simulator = PDDLStateSimulatorAdvanced(
            self.DOMAIN,
            self._problem("(p a)"),
        )
        metrics = simulator.calculate_metrics(["(act a c)"], 1)
        self.assertEqual(metrics["Executability"], 0.0)
        self.assertIn("Precondition failed", metrics["Error"])
        self.assertEqual(metrics["FailedAtStep"], 1)
        self.assertEqual(metrics["FailedAction"], "(act a c)")
        # The universal precondition is expanded to the offending binding.
        self.assertIn("(q a)", metrics["FailedPreconditions"])

    def test_valid_plan_has_no_failure_diagnostics(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.DOMAIN,
            self._problem("(p a) (q a)"),
        )
        metrics = simulator.calculate_metrics(["(act a c)"], 1)
        self.assertIsNone(metrics["FailedAtStep"])
        self.assertIsNone(metrics["FailedAction"])
        self.assertEqual(metrics["FailedPreconditions"], [])

    def test_valid_plan_reaches_goal(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.DOMAIN,
            self._problem("(p a) (q a)"),
        )
        metrics = simulator.calculate_metrics(["(act a c)"], 1)
        self.assertEqual(metrics["Executability"], 1.0)
        self.assertEqual(metrics["Completeness"], 1.0)
        self.assertEqual(metrics["Optimality"], 1.0)

    def test_truncated_plan_is_incomplete(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.DOMAIN,
            self._problem("(p a) (q a)"),
        )
        metrics = simulator.calculate_metrics([], 1)
        self.assertEqual(metrics["Completeness"], 0.0)
        self.assertEqual(metrics["Error"], "Empty plan")


class DatasetGoldPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for variant in VARIANTS:
            for topology_id, config in SMOKE_TASKS:
                directory = os.path.join(
                    ROOT, "output", "benchmark_variants", variant, "semantic",
                    topology_id, config,
                )
                files = [
                    os.path.join(directory, name)
                    for name in ("domain.pddl", "problem.pddl", "gold_plan.txt")
                ]
                if not all(os.path.isfile(path) for path in files):
                    raise unittest.SkipTest("final benchmark dataset is not built")
                cls.cases.append((variant, topology_id, directory))

    def test_gold_plans_score_perfectly(self):
        for variant, topology_id, directory in self.cases:
            with self.subTest(variant=variant, topology=topology_id):
                with open(os.path.join(directory, "domain.pddl"), encoding="utf-8") as handle:
                    domain = handle.read()
                with open(os.path.join(directory, "problem.pddl"), encoding="utf-8") as handle:
                    problem = handle.read()
                with open(os.path.join(directory, "gold_plan.txt"), encoding="utf-8") as handle:
                    gold = handle.read()
                plan = extract_plan_actions(gold)
                simulator = PDDLStateSimulatorAdvanced(domain, problem)
                metrics = simulator.calculate_metrics(plan, len(plan))
                self.assertEqual(metrics["Executability"], 1.0)
                self.assertEqual(metrics["Completeness"], 1.0)
                self.assertEqual(metrics["Optimality"], 1.0)
                self.assertIsNone(metrics["Error"])


if __name__ == "__main__":
    unittest.main()

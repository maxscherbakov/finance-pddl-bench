"""Tests for the LLM plan evaluator (``metric_evalutor.py``)."""

from __future__ import annotations

import csv
import json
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
                # A valid gold plan never needs forcing.
                self.assertEqual(metrics["ForcedExecutability"], 1.0)
                self.assertEqual(metrics["ForcedCompleteness"], 1.0)
                self.assertEqual(metrics["ForcedOptimality"], 1.0)
                self.assertEqual(metrics["ForcedSteps"], 0)
                self.assertEqual(metrics["ForcedErrorCounts"], {})
                self.assertIsNone(metrics["ForcedError"])


class ForcedMetricTests(unittest.TestCase):
    """Forced metrics on the real benchmark (a configuration with mode clones)."""

    TOPOLOGY = "bottleneck_low_20_b5"
    CONFIG = "a05_t03_p04"

    @classmethod
    def setUpClass(cls):
        cls.directory = os.path.join(
            ROOT, "output", "benchmark_variants", "base", "semantic",
            cls.TOPOLOGY, cls.CONFIG,
        )
        required = [
            os.path.join(cls.directory, name)
            for name in ("domain.pddl", "problem.pddl", "gold_plan.txt")
        ]
        if not all(os.path.isfile(path) for path in required):
            raise unittest.SkipTest("final benchmark dataset is not built")
        with open(os.path.join(cls.directory, "domain.pddl"), encoding="utf-8") as handle:
            cls.domain = handle.read()
        with open(os.path.join(cls.directory, "problem.pddl"), encoding="utf-8") as handle:
            cls.problem = handle.read()
        with open(os.path.join(cls.directory, "gold_plan.txt"), encoding="utf-8") as handle:
            cls.gold = extract_plan_actions(handle.read())
        cls.simulator = PDDLStateSimulatorAdvanced(cls.domain, cls.problem)

    def _metrics(self, plan, **kwargs):
        return self.simulator.calculate_metrics(plan, len(self.gold), **kwargs)

    def test_base_action_instead_of_clone_is_forced(self):
        index = next(
            i for i, line in enumerate(self.gold) if "process_vip_step" in line
        )
        plan = list(self.gold)
        plan[index] = plan[index].replace(
            "process_vip_step", "process_standard_step"
        )

        metrics = self._metrics(plan)

        self.assertLess(metrics["Executability"], 1.0)
        self.assertEqual(metrics["ForcedExecutability"], 1.0)
        self.assertEqual(metrics["ForcedCompleteness"], 1.0)
        self.assertEqual(metrics["ForcedOptimality"], 1.0)
        self.assertEqual(metrics["ForcedSteps"], 1)
        self.assertEqual(
            metrics["ForcedErrorCounts"], {"mode_variant_mismatch": 1}
        )
        self.assertIsNone(metrics["ForcedFailedAtStep"])
        forced_step = metrics["ForcedStepTrace"][index]
        self.assertEqual(forced_step["status"], "forced")
        self.assertEqual(forced_step["category"], "mode_variant_mismatch")
        self.assertEqual(forced_step["severity"], "non_critical")

    def test_wrong_clone_is_forced(self):
        index = next(
            i for i, line in enumerate(self.gold) if "process_vip_step" in line
        )
        plan = list(self.gold)
        plan[index] = plan[index].replace(
            "process_vip_step", "process_corporate_step"
        )

        metrics = self._metrics(plan)

        self.assertLess(metrics["Executability"], 1.0)
        self.assertEqual(metrics["ForcedExecutability"], 1.0)
        self.assertEqual(metrics["ForcedCompleteness"], 1.0)
        self.assertEqual(metrics["ForcedSteps"], 1)
        self.assertIn(
            "mode_variant_mismatch", metrics["ForcedErrorCounts"]
        )

    def test_metadata_mapping_does_not_change_result(self):
        index = next(
            i for i, line in enumerate(self.gold) if "process_vip_step" in line
        )
        plan = list(self.gold)
        plan[index] = plan[index].replace(
            "process_vip_step", "process_standard_step"
        )
        mapping_path = os.path.join(self.directory, "mapping.json")
        if not os.path.isfile(mapping_path):
            self.skipTest("mapping.json is not available")
        with open(mapping_path, encoding="utf-8") as handle:
            metadata = json.load(handle)

        plain = self._metrics(plan)
        hinted = self._metrics(plan, metadata=metadata)

        for key in (
            "Executability",
            "ForcedExecutability",
            "ForcedCompleteness",
            "ForcedSteps",
            "ForcedErrorCounts",
        ):
            self.assertEqual(plain[key], hinted[key], key)

    def test_fabricated_transition_is_critical(self):
        plan = [
            "(process_standard_step application_intake "
            "application_intake_case_retail_branch_open_case "
            "application_intake_case_sme_branch_close_case)"
        ]
        metrics = self._metrics(plan)

        self.assertEqual(metrics["Executability"], 0.0)
        self.assertEqual(metrics["ForcedExecutability"], 0.0)
        self.assertEqual(metrics["ForcedSteps"], 0)
        self.assertEqual(metrics["ForcedErrorCategory"], "invalid_transition")
        self.assertEqual(metrics["ForcedErrorSeverity"], "critical")
        self.assertEqual(metrics["ForcedFailedAtStep"], 1)

    def test_missing_predecessor_is_critical(self):
        plan = list(self.gold)
        del plan[0]
        metrics = self._metrics(plan)

        self.assertEqual(metrics["ForcedSteps"], 0)
        self.assertEqual(metrics["ForcedErrorCategory"], "ordering_violation")
        self.assertEqual(metrics["ForcedErrorSeverity"], "critical")
        self.assertEqual(
            metrics["ForcedExecutability"], metrics["Executability"]
        )

    def test_unknown_action_is_critical(self):
        plan = ["(no_such_action a b c)"] + list(self.gold)
        metrics = self._metrics(plan)

        self.assertEqual(metrics["ForcedExecutability"], 0.0)
        self.assertEqual(metrics["ForcedSteps"], 0)
        self.assertEqual(metrics["ForcedErrorCategory"], "unknown_action")
        self.assertEqual(metrics["ForcedFailedAtStep"], 1)

    def test_forced_metrics_are_at_least_strict(self):
        # Any non-critical failure can only extend the valid prefix.
        index = next(
            i for i, line in enumerate(self.gold) if "process_vip_step" in line
        )
        plan = list(self.gold)
        plan[index] = plan[index].replace(
            "process_vip_step", "process_standard_step"
        )
        metrics = self._metrics(plan)
        self.assertGreaterEqual(
            metrics["ForcedExecutability"], metrics["Executability"]
        )
        self.assertGreaterEqual(
            metrics["ForcedValidSteps"], metrics["ValidSteps"]
        )


class ForcedPolicyTests(unittest.TestCase):
    """Synthetic domains for the individual severity rules."""

    REQUIREMENT_DOMAIN = """
    (define (domain d)
      (:requirements :strips :typing :adl)
      (:types obj)
      (:predicates (p ?x - obj) (req ?x - obj) (marked ?x - obj) (done))
      (:action act
        :parameters (?x - obj)
        :precondition (and (p ?x) (req ?x))
        :effect (and (done)
          (forall (?y - obj) (when (marked ?y) (not (marked ?y)))))))
    """

    REQUIREMENT_PROBLEM = """
    (define (problem pr) (:domain d)
      (:objects a b - obj)
      (:init (p b) (marked a))
      (:goal (and (done) (not (marked a)))))
    """

    def test_static_requirement_is_forced_and_effects_are_applied(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.REQUIREMENT_DOMAIN, self.REQUIREMENT_PROBLEM
        )
        metrics = simulator.calculate_metrics(["(act b)"], 1)

        self.assertEqual(metrics["Executability"], 0.0)
        self.assertEqual(metrics["ForcedExecutability"], 1.0)
        self.assertEqual(metrics["ForcedSteps"], 1)
        self.assertEqual(
            metrics["ForcedErrorCounts"], {"static_requirement_missing": 1}
        )
        # The forced step really applied its ``forall``/``when`` effect:
        # ``marked a`` was removed, so the goal is reached.
        self.assertTrue(metrics["ForcedGoalReached"])
        self.assertEqual(metrics["ForcedCompleteness"], 1.0)

    TYPE_DOMAIN = """
    (define (domain td)
      (:requirements :strips :typing)
      (:types t1 t2 - object)
      (:predicates (done))
      (:action act
        :parameters (?x - t1)
        :precondition ()
        :effect (done)))
    """

    TYPE_PROBLEM = """
    (define (problem tp) (:domain td)
      (:objects a - t2 b - t1)
      (:init)
      (:goal (done)))
    """

    def test_argument_validation_is_opt_in(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.TYPE_DOMAIN, self.TYPE_PROBLEM
        )

        default = simulator.calculate_metrics(["(act a)"], 1)
        validated = simulator.calculate_metrics(
            ["(act a)"], 1, validate_arguments=True
        )

        # Historical behaviour: no type check, so the action applies.
        self.assertEqual(default["Executability"], 1.0)
        self.assertEqual(validated["Executability"], 0.0)
        self.assertEqual(validated["ForcedErrorCategory"], "type_mismatch")
        self.assertEqual(validated["ForcedErrorSeverity"], "critical")

        unknown = simulator.calculate_metrics(
            ["(act c)"], 1, validate_arguments=True
        )
        self.assertEqual(unknown["ForcedErrorCategory"], "unknown_object")
        self.assertEqual(unknown["ForcedSteps"], 0)

    CLONE_DOMAIN = """
    (define (domain md)
      (:requirements :strips :typing)
      (:types obj)
      (:predicates
        (base_ready ?x - obj) (clone_ready ?x - obj)
        (base_done) (clone_done))
      (:action base
        :parameters (?x - obj)
        :precondition (base_ready ?x)
        :effect (base_done))
      (:action clone
        :parameters (?x - obj)
        :precondition (clone_ready ?x)
        :effect (clone_done)))
    """

    CLONE_PROBLEM = """
    (define (problem mp) (:domain md)
      (:objects a - obj)
      (:init (clone_ready a))
      (:goal (base_done)))
    """

    def test_explicit_clone_groups_metadata(self):
        simulator = PDDLStateSimulatorAdvanced(
            self.CLONE_DOMAIN, self.CLONE_PROBLEM
        )
        plan = ["(base a)"]

        without_meta = simulator.calculate_metrics(plan, 1)
        with_meta = simulator.calculate_metrics(
            plan, 1, metadata={"clone_groups": {"g": ["base", "clone"]}}
        )

        self.assertEqual(without_meta["ForcedSteps"], 1)
        self.assertEqual(
            without_meta["ForcedErrorCounts"],
            {"static_requirement_missing": 1},
        )
        # With the hint, the applicable ``clone`` sibling identifies the
        # failure as a wrong action variant rather than a missing requirement.
        self.assertEqual(
            with_meta["ForcedErrorCounts"], {"mode_variant_mismatch": 1}
        )


class GlmForcedMetricTests(unittest.TestCase):
    """Regression check on the saved GLM smoke run (optional artifact)."""

    RESULTS = os.path.join(ROOT, "output", "llm_eval_4", "smoke_results.csv")

    def test_glm_forced_metrics_are_monotone(self):
        if not os.path.isfile(self.RESULTS):
            self.skipTest("llm_eval_4 smoke results are not available")

        checked = 0
        with open(self.RESULTS, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if "glm" not in row["model"]:
                    continue
                raw_path = os.path.join(ROOT, row["raw_response_path"])
                task_path = os.path.join(ROOT, row["task_path"])
                if not os.path.isfile(raw_path):
                    continue
                with open(os.path.join(task_path, "domain.pddl"), encoding="utf-8") as f:
                    domain = f.read()
                with open(os.path.join(task_path, "problem.pddl"), encoding="utf-8") as f:
                    problem = f.read()
                with open(os.path.join(task_path, "gold_plan.txt"), encoding="utf-8") as f:
                    gold_len = len(extract_plan_actions(f.read()))
                with open(raw_path, encoding="utf-8") as f:
                    plan = extract_plan_actions(f.read())

                metrics = PDDLStateSimulatorAdvanced(
                    domain, problem
                ).calculate_metrics(plan, gold_len)

                self.assertGreaterEqual(
                    metrics["ForcedExecutability"],
                    metrics["Executability"] - 1e-12,
                )
                self.assertGreaterEqual(
                    metrics["ForcedValidSteps"], metrics["ValidSteps"]
                )
                non_critical = {
                    "mode_variant_mismatch",
                    "mode_argument_mismatch",
                    "static_requirement_missing",
                }
                if set(metrics["ForcedErrorCounts"]) <= non_critical:
                    self.assertIsNone(metrics["ForcedFailedAtStep"])
                checked += 1

        if checked == 0:
            self.skipTest("no GLM rows with raw responses")


if __name__ == "__main__":
    unittest.main()

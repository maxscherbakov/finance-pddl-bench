"""Tests for the optimal-planner wrapper (no planner is executed)."""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import step_generator.downward_utils as downward_utils  # noqa: E402
from step_generator.downward_utils import (  # noqa: E402
    OPTIMAL_AXIOM_FALLBACK,
    OPTIMAL_MODE,
    _normalise_timeout,
    run_optimal_planner,
)


class TimeoutNormalisationTests(unittest.TestCase):
    def test_zero_and_negative_mean_unlimited(self):
        self.assertIsNone(_normalise_timeout(0))
        self.assertIsNone(_normalise_timeout(-1))
        self.assertIsNone(_normalise_timeout(None))

    def test_positive_timeout_is_kept(self):
        self.assertEqual(_normalise_timeout(300), 300)
        self.assertEqual(_normalise_timeout(0.5), 0.5)


class OptimalPlannerTests(unittest.TestCase):
    def test_primary_optimal_run_is_returned(self):
        calls = []

        def fake(*args, **kwargs):
            calls.append((args, kwargs))
            return {"success": True, "steps": 7}

        with mock.patch.object(downward_utils, "run_fast_downward", fake):
            result = run_optimal_planner(
                "d.pddl", "p.pddl", plan_file="plan", timeout=0
            )

        self.assertEqual(result["steps"], 7)
        self.assertEqual(len(calls), 1)
        _, kwargs = calls[0]
        self.assertEqual(kwargs["mode"], OPTIMAL_MODE)
        self.assertTrue(kwargs["require_optimal"])
        self.assertEqual(kwargs["timeout"], 0)

    def test_axiom_fallback_uses_admissible_astar(self):
        calls = []

        def fake(*args, **kwargs):
            calls.append((args, kwargs))
            if len(calls) == 1:
                return {
                    "success": False,
                    "stdout": "cost partitioning does not support axioms",
                    "stderr": "",
                }
            return {"success": True, "steps": 11}

        with mock.patch.object(downward_utils, "run_fast_downward", fake):
            result = run_optimal_planner("d.pddl", "p.pddl")

        self.assertEqual(result["steps"], 11)
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["fallback_reason"], "axioms")
        self.assertEqual(len(calls), 2)
        _, kwargs = calls[1]
        self.assertEqual(kwargs["mode"], OPTIMAL_AXIOM_FALLBACK)
        self.assertTrue(kwargs["require_optimal"])

    def test_timeout_is_not_retried_with_greedy_planner(self):
        calls = []

        def fake(*args, **kwargs):
            calls.append((args, kwargs))
            return {"success": False, "timeout": True}

        with mock.patch.object(downward_utils, "run_fast_downward", fake):
            result = run_optimal_planner("d.pddl", "p.pddl")

        self.assertFalse(result["success"])
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()

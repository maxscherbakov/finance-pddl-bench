"""Tests for the extra P2/P3 semantic checks."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_generator.semantic_mapper import DEFAULT_PACK_PATH, Mapping, load_pack  # noqa: E402
from step_generator.validation.semantic_checks import check_chain_order  # noqa: E402


class ChainOrderTests(unittest.TestCase):
    def setUp(self):
        self.pack = load_pack(DEFAULT_PACK_PATH)
        self.mapping = Mapping()

    def _check(self, *steps, allow_repeats=True):
        plan = [
            ("execute_worker_task", before, after)
            for before, after in zip(steps, steps[1:])
        ]
        return check_chain_order(
            self.mapping,
            [],
            [],
            plan,
            self.pack,
            allow_repeats=allow_repeats,
        )

    def test_sequential_steps_pass(self):
        issues = self._check(
            "case_operator_1_step_0_open_case",
            "case_operator_1_step_1_review",
            "case_operator_1_step_2_validate",
        )
        self.assertEqual(issues, [])

    def test_shortcut_forward_jump_passes(self):
        # The suboptimal datasets insert edges that skip intermediate steps.
        issues = self._check(
            "case_operator_1_step_0_open_case",
            "case_operator_1_step_2_validate",
            "case_operator_1_step_4_approve",
        )
        self.assertEqual(issues, [])

    def test_backwards_jump_fails(self):
        issues = self._check(
            "case_operator_1_step_1_review",
            "case_operator_1_step_4_approve",
            "case_operator_1_step_2_validate",
        )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["check"], "P2.3")

    def test_reset_to_zero_passes(self):
        issues = self._check(
            "case_operator_1_step_1_review",
            "case_operator_1_step_4_approve",
            "case_operator_1_step_0_open_case",
            "case_operator_1_step_1_review",
        )
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()

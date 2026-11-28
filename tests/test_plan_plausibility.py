"""Tests for the plan plausibility validator."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_generator.semantic_mapper import DEFAULT_PACK_PATH, load_pack  # noqa: E402
from step_generator.validation.plan_plausibility import (  # noqa: E402
    _plan_edges,
    check_instance,
    find_abstract_plan,
    parse_source_task,
)

PACK = load_pack(DEFAULT_PACK_PATH)


class SourceFamilyTests(unittest.TestCase):
    def test_phase_branch_task(self):
        task = parse_source_task("phase_2_branch_3_task_4", PACK)
        self.assertEqual((task.kind, task.chain, task.stage, task.step), ("branch", ("branch", 3), 2, 4))
        start = parse_source_task("phase_1_branch_1_task_start", PACK)
        self.assertEqual(start.step, 0)
        end = parse_source_task("phase_3_branch_2_task_end", PACK)
        self.assertGreater(end.step, 1000)

    def test_worker_and_main(self):
        worker = parse_source_task("worker_2_step_5", PACK)
        self.assertEqual((worker.kind, worker.chain, worker.step), ("worker", ("worker", 2), 5))
        main = parse_source_task("main_step_7", PACK)
        self.assertEqual((main.kind, main.chain, main.step), ("main", ("main",), 7))

    def test_unknown_symbols_are_ignored(self):
        self.assertIsNone(parse_source_task("phase_1", PACK))
        self.assertIsNone(parse_source_task("level_2", PACK))
        self.assertIsNone(parse_source_task("mode_0", PACK))


class EdgeOrderTests(unittest.TestCase):
    def setUp(self):
        self.inverse = {
            "application_intake_case_1_open_case": "phase_1_branch_1_task_start",
            "application_intake_case_1_step_1_verify_income": "phase_1_branch_1_task_1",
            "underwriting_review_case_1_step_1_score_credit": "phase_2_branch_1_task_1",
            "disbursement_case_1_step_1_approve_terms": "phase_3_branch_1_task_1",
        }

    def _plan(self, *targets):
        lines = []
        for before, after in zip(targets, targets[1:]):
            lines.append(f"(process_standard_step {before} {after})")
        return "\n".join(lines)

    def test_forward_plan_has_no_violations(self):
        plan = self._plan(
            "application_intake_case_1_open_case",
            "application_intake_case_1_step_1_verify_income",
        )
        edges, stage, step, cross, _ = _plan_edges(plan, self.inverse, PACK)
        self.assertEqual((edges, stage, step, cross), (1, 0, 0, 0))

    def test_stage_regression_is_detected(self):
        plan = self._plan(
            "disbursement_case_1_step_1_approve_terms",
            "application_intake_case_1_step_1_verify_income",
        )
        _, stage, step, _, samples = _plan_edges(plan, self.inverse, PACK)
        self.assertEqual(stage, 1)
        self.assertEqual(step, 0)
        self.assertEqual(samples[0]["kind"], "stage")

    def test_step_regression_inside_chain_is_detected(self):
        inverse = {
            "application_intake_case_1_step_2_check_identity": "phase_1_branch_1_task_2",
            "application_intake_case_1_step_1_verify_income": "phase_1_branch_1_task_1",
        }
        plan = self._plan(
            "application_intake_case_1_step_2_check_identity",
            "application_intake_case_1_step_1_verify_income",
        )
        _, stage, step, _, samples = _plan_edges(plan, inverse, PACK)
        self.assertEqual(stage, 0)
        self.assertEqual(step, 1)
        self.assertEqual(samples[0]["kind"], "step")

    def test_cross_chain_edges_only_check_stage(self):
        inverse = {
            "application_intake_case_1_step_3": "phase_1_branch_1_task_3",
            "application_intake_case_2_step_1_verify_income": "phase_1_branch_2_task_1",
        }
        plan = self._plan(
            "application_intake_case_1_step_3",
            "application_intake_case_2_step_1_verify_income",
        )
        _, stage, step, cross, _ = _plan_edges(plan, inverse, PACK)
        self.assertEqual((stage, step, cross), (0, 0, 1))


class InstanceCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="plausibility_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.semantic = os.path.join(self.tmp, "root", "semantic", "case")
        self.abstract = os.path.join(self.tmp, "root", "abstract", "case")
        os.makedirs(self.semantic)
        os.makedirs(self.abstract)
        self.mapping = {
            "objects": {
                "phase_1_branch_1_task_start": "application_intake_case_1_open_case",
                "phase_1_branch_1_task_1": "application_intake_case_1_step_1_verify_income",
                "phase_2_branch_1_task_1": "underwriting_review_case_1_step_1_score_credit",
            },
            "constants": {},
            "fallbacks": [],
        }
        self._write("mapping.json", json.dumps(self.mapping))
        self._write_plan(
            self.abstract,
            "(process_standard_step a b)",
            "(process_standard_step b c)",
        )
        self._write_plan(
            self.semantic,
            "(process_standard_step application_intake_case_1_open_case "
            "application_intake_case_1_step_1_verify_income)\n"
            "(process_standard_step application_intake_case_1_step_1_verify_income "
            "underwriting_review_case_1_step_1_score_credit)",
        )

    def _write(self, name, text):
        with open(os.path.join(self.semantic, name), "w", encoding="utf-8") as handle:
            handle.write(text)

    def _write_plan(self, directory, *lines):
        with open(os.path.join(directory, "gold_plan.txt"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def test_ok_instance(self):
        record = check_instance(self.semantic, os.path.join(self.tmp, "root"), PACK)
        self.assertEqual(record["status"], "ok", record["issues"])
        self.assertIs(record["length_ok"], True)

    def test_plan_length_mismatch_is_reported(self):
        self._write_plan(
            self.abstract,
            "(process_standard_step a b)",
            "(process_standard_step b c)",
            "(process_standard_step c d)",
        )
        record = check_instance(self.semantic, os.path.join(self.tmp, "root"), PACK)
        self.assertEqual(record["status"], "failed")
        self.assertIn("plan length changed", record["issues"])

    def test_unknown_name_fails(self):
        self.mapping["objects"]["phase_1_branch_1_task_2"] = "unknown_object_1"
        self._write("mapping.json", json.dumps(self.mapping))
        record = check_instance(self.semantic, os.path.join(self.tmp, "root"), PACK)
        self.assertEqual(record["status"], "failed")
        self.assertIn("unknown names", record["issues"])

    def test_find_abstract_plan_accepts_nested_out(self):
        nested = os.path.join(self.tmp, "nested", "out")
        os.makedirs(nested)
        with open(os.path.join(nested, "gold_plan.txt"), "w", encoding="utf-8") as handle:
            handle.write("x\n")
        self.assertEqual(
            find_abstract_plan(os.path.join(self.tmp, "nested")),
            os.path.join(nested, "gold_plan.txt"),
        )


if __name__ == "__main__":
    unittest.main()

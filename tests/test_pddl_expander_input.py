"""Input-validation tests for the expander entry point."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pddl_expander import _is_define_form, process_task_folder  # noqa: E402


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="expander_input_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))

    def _write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_define_form_detection(self):
        self.assertTrue(_is_define_form(["define", ["problem", "p"]]))
        self.assertFalse(_is_define_form([]))
        self.assertFalse(_is_define_form("define"))
        self.assertFalse(_is_define_form(["define"]))

    def test_empty_problem_fails_without_writing(self):
        self._write("domain.pddl", "(define (domain d))")
        self._write("problem.pddl", "")
        result = process_task_folder(
            input_folder=self.tmp,
            output_folder=os.path.join(self.tmp, "out"),
            targets={"add_actions": 0, "add_types": 0, "add_predicates": 0},
            planner_dir=os.path.join(self.tmp, "no-planner"),
        )
        self.assertFalse(result["success"])
        self.assertIn("problem.pddl", result["error"])
        self.assertFalse(
            os.path.exists(os.path.join(self.tmp, "out", "common", "problem.pddl"))
        )

    def test_empty_domain_fails(self):
        self._write("domain.pddl", "")
        self._write("problem.pddl", "(define (problem p) (:domain d))")
        result = process_task_folder(
            input_folder=self.tmp,
            output_folder=os.path.join(self.tmp, "out"),
            targets={"add_actions": 0, "add_types": 0, "add_predicates": 0},
            planner_dir=os.path.join(self.tmp, "no-planner"),
        )
        self.assertFalse(result["success"])
        self.assertIn("domain.pddl", result["error"])


if __name__ == "__main__":
    unittest.main()

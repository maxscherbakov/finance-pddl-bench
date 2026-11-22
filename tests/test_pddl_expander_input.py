"""Input-validation and seed-determinism tests for the expander entry point."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pddl_parser import parse_pddl  # noqa: E402
from step_generator.pddl_expander import (  # noqa: E402
    PDDLExpander,
    _is_define_form,
    process_task_folder,
)
from step_generator.shuffler import structure_signature  # noqa: E402

DATA_ROOT = os.path.join(ROOT, "data", "planbench_data")
SHUFFLED_ROOT = os.path.join(ROOT, "data", "planbench_data_shuffled")
SEED_REL = os.path.join(
    "experiment_scenarios_3_phases", "20_actions_in_phase",
    "linear_without_semantic", "branches_5",
)
SEED_TARGETS = {"add_actions": 5, "add_types": 7, "add_predicates": 8}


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


class ExpansionSeedTests(unittest.TestCase):
    """The seeded ablation must not depend on the presentation order of :init."""

    def _expand(self, root):
        source = os.path.join(root, SEED_REL)
        with open(
            os.path.join(source, "domain.pddl"), encoding="utf-8"
        ) as handle:
            domain = parse_pddl(handle.read())
        with open(
            os.path.join(source, "problem.pddl"), encoding="utf-8"
        ) as handle:
            problem = parse_pddl(handle.read())
        expander = PDDLExpander(domain, problem, SEED_TARGETS, main_seed=42)
        return expander.process()

    def test_init_order_does_not_change_the_expanded_task(self):
        if not os.path.isdir(os.path.join(DATA_ROOT, SEED_REL)):
            self.skipTest("planbench_data is not available")
        if not os.path.isdir(os.path.join(SHUFFLED_ROOT, SEED_REL)):
            self.skipTest("planbench_data_shuffled is not available")

        base = self._expand(DATA_ROOT)
        shuffled = self._expand(SHUFFLED_ROOT)
        self.assertEqual(
            structure_signature(*base),
            structure_signature(*shuffled),
        )

    def test_same_input_and_seed_is_deterministic(self):
        if not os.path.isdir(os.path.join(DATA_ROOT, SEED_REL)):
            self.skipTest("planbench_data is not available")
        first = self._expand(DATA_ROOT)
        second = self._expand(DATA_ROOT)
        self.assertEqual(structure_signature(*first), structure_signature(*second))


if __name__ == "__main__":
    unittest.main()

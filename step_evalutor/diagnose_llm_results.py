"""Explain why an LLM plan did not execute.

The evaluator reports ``Executability = valid_steps / llm_steps``, i.e. the
length of the valid prefix.  A score of 0 or a small number is often caused by
the model picking the wrong action *schema* while keeping the right objects,
or by comparing the answer with the wrong variant's gold plan.  This script
prints the first invalid step, the false precondition literals, and (when
available) a gold action that uses the same objects and would be valid in the
same state.

Usage::

    python diagnose_llm_results.py
    python diagnose_llm_results.py --csv output/llm_eval/smoke_results.csv
    python diagnose_llm_results.py --write output/llm_eval/smoke_diagnostics.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_evalutor.metric_evalutor import (  # noqa: E402
    PDDLStateSimulatorAdvanced,
    extract_plan_actions,
    parse_action_call,
)


def _state_before_failure(
    simulator: PDDLStateSimulatorAdvanced, plan: list[str], failed_at: int
) -> set[str]:
    state = set(simulator.initial_state)
    for action_line in plan[: failed_at - 1]:
        parsed = parse_action_call(action_line)
        if not parsed or parsed[0] not in simulator.actions:
            continue
        schema = simulator.actions[parsed[0]]
        binding = dict(zip(schema["params"], parsed[1:]))
        if simulator._evaluate(schema["precondition"], state, binding):
            simulator._apply_effects_recursive(schema["effect"], state, binding)
    return state


def _gold_alternatives(
    simulator: PDDLStateSimulatorAdvanced,
    gold_plan: list[str],
    args: list[str],
    state: set[str],
) -> list[tuple[str, bool]]:
    alternatives: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()
    for gold_line in gold_plan:
        parsed = parse_action_call(gold_line)
        if not parsed or parsed[1:] != args:
            continue
        schema = simulator.actions.get(parsed[0])
        if schema is None:
            continue
        binding = dict(zip(schema["params"], parsed[1:]))
        valid = simulator._evaluate(schema["precondition"], state, binding)
        key = (gold_line, valid)
        if key not in seen:
            seen.add(key)
            alternatives.append(key)
    return alternatives


def diagnose_row(row: dict[str, Any]) -> dict[str, Any]:
    task_path = os.path.join(ROOT, str(row["task_path"]))
    domain = open(os.path.join(task_path, "domain.pddl"), encoding="utf-8").read()
    problem = open(os.path.join(task_path, "problem.pddl"), encoding="utf-8").read()
    gold_text = open(os.path.join(task_path, "gold_plan.txt"), encoding="utf-8").read()
    raw_text = open(
        os.path.join(ROOT, str(row["raw_response_path"])), encoding="utf-8"
    ).read()

    simulator = PDDLStateSimulatorAdvanced(domain, problem)
    plan = extract_plan_actions(raw_text)
    gold = extract_plan_actions(gold_text)

    failed_at = row.get("FailedAtStep")
    result: dict[str, Any] = {
        "model": row["model"],
        "variant": row["variant"],
        "topology": row["topology_id"],
        "valid/total": f"{int(row['valid_steps'])}/{int(row['llm_steps'])}",
        "Executability": round(float(row["Executability"]), 4),
        "failed_at": None if pd.isna(failed_at) else int(failed_at),
        "failed_action": "",
        "false_preconditions": "",
        "first_diff_vs_gold_step": None,
        "llm_line_at_first_diff": "",
        "gold_line_at_first_diff": "",
        "gold_with_same_args": "",
        "gold_action_valid_here": "",
    }

    for diff_index, (llm_line, gold_line) in enumerate(zip(plan, gold), start=1):
        if llm_line != gold_line:
            result["first_diff_vs_gold_step"] = diff_index
            result["llm_line_at_first_diff"] = llm_line
            result["gold_line_at_first_diff"] = gold_line
            break

    if pd.isna(failed_at):
        return result

    index = int(failed_at)
    failed_line = plan[index - 1] if index - 1 < len(plan) else ""
    parsed = parse_action_call(failed_line)
    args = parsed[1:] if parsed else []
    state = _state_before_failure(simulator, plan, index)
    alternatives = _gold_alternatives(simulator, gold, args, state)

    false_preconditions = row.get("FailedPreconditions", "")
    if isinstance(false_preconditions, (list, tuple)):
        false_preconditions = " | ".join(false_preconditions)
    elif pd.isna(false_preconditions):
        false_preconditions = ""

    result.update(
        {
            "failed_action": failed_line,
            "false_preconditions": str(false_preconditions),
            "gold_with_same_args": " | ".join(line for line, _ in alternatives),
            "gold_action_valid_here": " | ".join(
                f"{valid}" for _, valid in alternatives
            ),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=os.path.join(ROOT, "output", "llm_eval", "smoke_results.csv"),
        help="results CSV produced by test_models.ipynb",
    )
    parser.add_argument("--write", default="", help="optional path for the report CSV")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    report = pd.DataFrame([diagnose_row(row) for row in frame.to_dict("records")])
    for column in ("failed_at", "first_diff_vs_gold_step"):
        report[column] = pd.array(report[column], dtype="Int64")
    failures = report[report["failed_at"].notna()].copy()

    pd.set_option("display.max_colwidth", 140)
    print(f"rows: {len(report)}, failed: {len(failures)}")
    if failures.empty:
        print("All plans executed.")
        return
    print(
        failures[
            [
                "model",
                "variant",
                "topology",
                "valid/total",
                "failed_at",
                "failed_action",
                "false_preconditions",
            ]
        ].to_string(index=False)
    )
    print("\nFirst line that differs from this variant's gold plan:")
    print(
        failures[
            [
                "model",
                "variant",
                "topology",
                "first_diff_vs_gold_step",
                "llm_line_at_first_diff",
                "gold_line_at_first_diff",
            ]
        ].to_string(index=False)
    )
    print(
        "\nGold action(s) with the same object arguments and whether they are "
        "valid in the same state (False means the prefix itself is already wrong; "
        "an empty cell means the plan also chose different objects):"
    )
    print(
        failures[
            ["model", "variant", "topology", "gold_with_same_args", "gold_action_valid_here"]
        ].to_string(index=False)
    )

    if args.write:
        report.to_csv(args.write, index=False)
        print(f"\nReport written to {args.write}")


if __name__ == "__main__":
    main()

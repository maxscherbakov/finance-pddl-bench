"""Notebook-facing reports built from evaluation results."""

from __future__ import annotations

from typing import Any

import pandas as pd

from step_evalutor.metric_evalutor import evaluate_plan

__all__ = ["failure_report", "validate_gold_plans"]


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def failure_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Show the first invalid action and false preconditions for both runs."""
    rows = []
    for _, row in frame.iterrows():
        strict_failed_at = row.get("FailedAtStep")
        forced_failed_at = row.get("ForcedFailedAtStep")
        forced_steps = _as_int(row.get("ForcedSteps"))
        if pd.isna(strict_failed_at) and pd.isna(forced_failed_at) and forced_steps == 0:
            continue
        rows.append({
            "model": row["model"],
            "variant": row["variant"],
            "topology": row["topology_id"],
            "strict valid/total": (
                f"{_as_int(row.get('valid_steps'))}/{_as_int(row.get('llm_steps'))}"
            ),
            "Executability": round(_as_float(row.get("Executability")), 4),
            "forced valid/total": (
                f"{_as_int(row.get('forced_valid_steps'))}/"
                f"{_as_int(row.get('llm_steps'))}"
            ),
            "ForcedExecutability": round(
                _as_float(row.get("ForcedExecutability")), 4
            ),
            "ForcedSteps": forced_steps,
            "strict_failed_at": (
                None if pd.isna(strict_failed_at) else _as_int(strict_failed_at)
            ),
            "forced_failed_at": (
                None if pd.isna(forced_failed_at) else _as_int(forced_failed_at)
            ),
            "strict_action": _as_text(row.get("FailedAction")),
            "forced_action": _as_text(row.get("ForcedFailedAction")),
            "strict_error": _as_text(row.get("Error")),
            "forced_error": _as_text(row.get("ForcedError")),
            "forced_categories": _as_text(row.get("ForcedErrorCounts")),
            "false_preconditions": _as_text(row.get("FailedPreconditions")),
            "forced_false_preconditions": _as_text(
                row.get("ForcedFailedPreconditions")
            ),
        })
    return pd.DataFrame(rows)


def validate_gold_plans(
    cases: list[dict[str, Any]], *, validate_arguments: bool = False
) -> pd.DataFrame:
    rows = []
    for case in cases:
        metrics = evaluate_plan(
            case["domain_pddl"],
            case["problem_pddl"],
            case["gold_text"],
            case["gold_steps"],
            metadata=case.get("metadata"),
            validate_arguments=validate_arguments,
        )
        rows.append({
            "variant": case["variant_id"],
            "topology": case["topology_id"],
            "config": case["config"],
            "gold_steps": case["gold_steps"],
            "executability": metrics["Executability"],
            "completeness": metrics["Completeness"],
            "optimality": metrics["Optimality"],
            "forced_executability": metrics["ForcedExecutability"],
            "forced_completeness": metrics["ForcedCompleteness"],
            "forced_optimality": metrics["ForcedOptimality"],
            "forced_steps": metrics["ForcedSteps"],
            "error": metrics["Error"] or "",
        })
        assert metrics["Executability"] == 1.0, (case["topology_id"], metrics)
        assert metrics["Completeness"] == 1.0, (case["topology_id"], metrics)
        assert metrics["Optimality"] == 1.0, (case["topology_id"], metrics)
        assert metrics["ForcedExecutability"] == 1.0, (case["topology_id"], metrics)
        assert metrics["ForcedCompleteness"] == 1.0, (case["topology_id"], metrics)
        assert metrics["ForcedOptimality"] == 1.0, (case["topology_id"], metrics)
        assert metrics["ForcedSteps"] == 0, (case["topology_id"], metrics)
    return pd.DataFrame(rows)

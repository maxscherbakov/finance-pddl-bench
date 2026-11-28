"""The evaluation loop: call models, score plans, append CSV rows.

The notebook keeps the run settings (models, scope, paths, flags) and passes
them in; this module contains only the mechanics.
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from step_evalutor.metric_evalutor import evaluate_plan
from step_evalutor.prompts import build_prompt
from step_evalutor.utils.llm_client import call_with_retries, usage_to_dict
from step_evalutor.utils.tasks import load_task

__all__ = [
    "RESULT_COLUMNS",
    "FORCED_RESULT_COLUMNS",
    "METRIC_ROW_COLUMNS",
    "run_evaluation",
]

RESULT_COLUMNS = [
    "timestamp",
    "model",
    "actual_model",
    "variant",
    "variant_kind",
    "topology_id",
    "config",
    "task_path",
    "gold_steps",
    "llm_steps",
    "valid_steps",
    "Executability",
    "Completeness",
    "Optimality",
    "LengthRatio",
    "GoalReached",
    "FailedAtStep",
    "FailedAction",
    "FailedPreconditions",
    "FailedErrorCategory",
    "FailedErrorSeverity",
    "Error",
    # -- forced metrics -----------------------------------------------------
    "forced_valid_steps",
    "ForcedExecutability",
    "ForcedCompleteness",
    "ForcedOptimality",
    "ForcedSteps",
    "ForcedGoalReached",
    "ForcedFailedAtStep",
    "ForcedFailedAction",
    "ForcedFailedPreconditions",
    "ForcedErrorCategory",
    "ForcedErrorSeverity",
    "ForcedErrorCounts",
    "ForcedError",
    # -- api / usage --------------------------------------------------------
    "api_error",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "api_cost_usd",
    "latency_sec",
    "prompt_chars",
    "response_chars",
    "raw_response_path",
    "request_id",
]

FORCED_RESULT_COLUMNS = [
    "forced_valid_steps",
    "ForcedExecutability",
    "ForcedCompleteness",
    "ForcedOptimality",
    "ForcedSteps",
    "ForcedGoalReached",
    "ForcedFailedAtStep",
    "ForcedFailedAction",
    "ForcedFailedPreconditions",
    "ForcedErrorCategory",
    "ForcedErrorSeverity",
    "ForcedErrorCounts",
    "ForcedError",
]

METRIC_ROW_COLUMNS = [
    "llm_steps",
    "valid_steps",
    "Executability",
    "Completeness",
    "Optimality",
    "LengthRatio",
    "GoalReached",
    "FailedAtStep",
    "FailedAction",
    "FailedPreconditions",
    "FailedErrorCategory",
    "FailedErrorSeverity",
    "Error",
    *FORCED_RESULT_COLUMNS,
]


def _join_values(values: Any) -> str:
    if not values:
        return ""
    if isinstance(values, str):
        return values
    return " | ".join(str(value) for value in values)


def _format_counts(counts: Any) -> str:
    if not counts:
        return ""
    return " | ".join(f"{key}={value}" for key, value in sorted(counts.items()))


def _metric_cell(metrics: dict[str, Any], column: str) -> Any:
    aliases = {
        "llm_steps": "PlanLength",
        "valid_steps": "ValidSteps",
        "forced_valid_steps": "ForcedValidSteps",
    }
    value = metrics.get(aliases.get(column, column))
    if column in {"FailedPreconditions", "ForcedFailedPreconditions"}:
        return _join_values(value)
    if column == "ForcedErrorCounts":
        return _format_counts(value)
    if column in {
        "FailedAction",
        "FailedErrorCategory",
        "FailedErrorSeverity",
        "Error",
        "ForcedFailedAction",
        "ForcedErrorCategory",
        "ForcedErrorSeverity",
        "ForcedError",
    }:
        return value or ""
    return value if value is not None else ""


def _metrics_row(gold_steps: int, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "gold_steps": int(gold_steps),
        **{
            column: _metric_cell(metrics, column)
            for column in METRIC_ROW_COLUMNS
        },
    }


def _case_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("model", "")),
        str(row.get("variant", "")),
        str(row.get("topology_id", "")),
        str(row.get("config", "")),
    )


def _load_processed(
    csv_path: Path, *, resume: bool
) -> set[tuple[str, str, str, str]]:
    if not resume or not csv_path.is_file() or csv_path.stat().st_size == 0:
        return set()
    try:
        existing = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось прочитать историю {csv_path}: {exc}")
        return set()
    return {_case_key(row) for row in existing.to_dict("records")}


def _append_row(csv_path: Path, row: dict[str, Any], write_header: bool) -> None:
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _ensure_csv_schema(csv_path: Path) -> None:
    """Add columns introduced by forced metrics to an existing CSV."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return
    try:
        existing = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось прочитать {csv_path}: {exc}")
        return
    missing = [column for column in RESULT_COLUMNS if column not in existing.columns]
    if not missing:
        return
    extra = [column for column in existing.columns if column not in RESULT_COLUMNS]
    if extra:
        print(f"В {csv_path.name} есть лишние колонки, они будут удалены: {extra}")
    for column in missing:
        existing[column] = pd.Series([""] * len(existing), dtype=object)
    existing[RESULT_COLUMNS].to_csv(csv_path, index=False)
    print(f"Схема {csv_path.name} обновлена: добавлены {missing}")


def _backfill_forced_metrics(
    csv_path: Path,
    *,
    enabled: bool,
    repo_root: Path,
    variants_root: Path,
    variants: list[dict[str, str]],
    validate_arguments: bool,
) -> int:
    """Re-evaluate saved raw answers to fill forced metrics for old rows."""
    if not enabled or not csv_path.is_file() or csv_path.stat().st_size == 0:
        return 0
    try:
        frame = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось прочитать {csv_path}: {exc}")
        return 0
    if "ForcedExecutability" not in frame.columns:
        return 0
    forced_values = pd.to_numeric(frame["ForcedExecutability"], errors="coerce")
    pending = frame.index[forced_values.isna()]
    if len(pending) == 0:
        return 0
    # The schema migration creates empty columns as float64; cast them to
    # object so ints/bools/strings can be written back.
    for column in FORCED_RESULT_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype(object)

    updated = 0
    for index in pending:
        row = frame.loc[index]
        raw_name = row.get("raw_response_path")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        raw_path = repo_root / raw_name
        if not raw_path.is_file():
            continue
        variant_id = str(row.get("variant", ""))
        topology_id = str(row.get("topology_id", ""))
        config = str(row.get("config", ""))
        try:
            case = load_task(
                repo_root=repo_root,
                variants_root=variants_root,
                variants=variants,
                variant_id=variant_id,
                task={"topology_id": topology_id, "config": config},
            )
            response_text = raw_path.read_text(encoding="utf-8")
            metrics = evaluate_plan(
                case["domain_pddl"],
                case["problem_pddl"],
                response_text,
                case["gold_steps"],
                metadata=case.get("metadata"),
                validate_arguments=validate_arguments,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  ! backfill {variant_id}/{topology_id}/{config}: {exc}")
            continue
        for column in FORCED_RESULT_COLUMNS:
            frame.at[index, column] = _metric_cell(metrics, column)
        updated += 1

    if updated:
        frame.to_csv(csv_path, index=False)
        print(f"Дозаполнены forced-метрики для {updated} старых строк в {csv_path.name}")
    return updated


def _empty_metrics(gold_steps: int, error: str) -> dict[str, Any]:
    return {
        "Executability": 0.0,
        "Completeness": 0.0,
        "Optimality": 0.0,
        "PlanLength": 0,
        "ValidSteps": 0,
        "GoalReached": False,
        "GoldPlanLength": int(gold_steps),
        "LengthRatio": 0.0,
        "FailedAtStep": None,
        "FailedAction": None,
        "FailedPreconditions": [],
        "FailedErrorCategory": None,
        "FailedErrorSeverity": None,
        "Error": error,
        "ForcedExecutability": 0.0,
        "ForcedCompleteness": 0.0,
        "ForcedOptimality": 0.0,
        "ForcedValidSteps": 0,
        "ForcedSteps": 0,
        "ForcedGoalReached": False,
        "ForcedFailedAtStep": None,
        "ForcedFailedAction": None,
        "ForcedFailedPreconditions": [],
        "ForcedError": error,
        "ForcedErrorCategory": None,
        "ForcedErrorSeverity": None,
        "ForcedErrorCounts": {},
    }


def _safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


def _repo_relative(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def run_evaluation(
    models: list[str],
    *,
    variants: list[dict[str, str]],
    tasks_by_variant: dict[str, list[dict[str, str]]],
    smoke_tasks: list[dict[str, str]],
    run_scope: str,
    client: Any,
    repo_root: Path,
    variants_root: Path,
    results_csv: Path,
    summary_json: Path,
    raw_dir: Path,
    resume: bool = True,
    dry_run: bool = False,
    backfill_forced: bool = False,
    validate_arguments: bool = False,
    max_retries: int = 3,
    model_params: dict[str, dict[str, Any]] = {},
    max_tokens: int | None = None,
    progress_every: int = 10,
) -> pd.DataFrame:
    csv_path = results_csv
    if resume:
        _ensure_csv_schema(csv_path)
        backfilled = _backfill_forced_metrics(
            csv_path,
            enabled=backfill_forced,
            repo_root=repo_root,
            variants_root=variants_root,
            variants=variants,
            validate_arguments=validate_arguments,
        )
    else:
        if csv_path.is_file() and csv_path.stat().st_size > 0:
            backup = csv_path.with_name(
                f"{csv_path.stem}.bak-{time.strftime('%Y%m%d-%H%M%S')}{csv_path.suffix}"
            )
            csv_path.replace(backup)
            print(f"RESUME=False: старый CSV сохранён как {backup.name}")
        backfilled = 0
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    processed = _load_processed(csv_path, resume=resume)
    rows: list[dict[str, Any]] = []
    failed = 0

    if not models:
        print("MODELS пуст: прогон не запускался.")
        return pd.DataFrame(columns=RESULT_COLUMNS)

    if not dry_run and client is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY не задан (или равен заглушке). "
            "Заполните .env или установите DRY_RUN = True."
        )

    task_plan = [
        (variant, task)
        for variant in variants
        for task in tasks_by_variant[variant["id"]]
    ]
    if not task_plan:
        print("Список задач пуст: проверьте RUN_SCOPE и manifest.csv.")
        return pd.DataFrame(columns=RESULT_COLUMNS)

    total = len(models) * len(task_plan)
    progress_every = max(1, int(progress_every))
    print(
        f"Режим {run_scope}: {len(models)} model(s) × {len(variants)} variants × "
        f"{len(task_plan) // len(variants)} tasks = {total} calls"
    )
    if backfilled:
        print(f"Дозаполнено старых строк: {backfilled}")

    done = 0
    for model_name in models:
        for variant, task in task_plan:
            done += 1
            key = (model_name, variant["id"], task["topology_id"], task["config"])
            log_this = (
                run_scope == "smoke"
                or done == 1
                or done % progress_every == 0
                or done == total
            )
            if key in processed:
                if log_this:
                    print(
                        f"  = skip (already done): {model_name} | {variant['id']} | "
                        f"{task['topology_id']}"
                    )
                continue

            if log_this:
                print(
                    f"  [{done}/{total}] {model_name} | {variant['id']} | "
                    f"{task['topology_id']}/{task['config']}"
                )
            case = load_task(
                repo_root=repo_root,
                variants_root=variants_root,
                variants=variants,
                variant_id=variant["id"],
                task=task,
            )
            prompt = build_prompt(case["domain_pddl"], case["problem_pddl"])
            timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            api_error = ""
            request_id = ""
            actual_model = model_name
            usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "api_cost_usd": None,
            }
            latency = 0.0

            if dry_run:
                response_text = case["gold_text"]
                actual_model = f"{model_name} (dry-run: gold plan)"
            else:
                try:
                    response, latency = call_with_retries(
                        prompt,
                        model_name,
                        client,
                        max_retries=max_retries,
                        model_params=model_params,
                        max_tokens=max_tokens,
                    )

                    response_text = response.choices[0].message.content or ""
                    usage = usage_to_dict(getattr(response, "usage", None))
                    request_id = str(getattr(response, "id", "") or "")
                    actual_model = str(
                        getattr(response, "model", model_name) or model_name
                    )
                except Exception as exc:  # noqa: BLE001
                    api_error = f"{type(exc).__name__}: {exc}"
                    print(f"Failed on task: {task} Error: {api_error}")
                    response_text = ""
                    failed += 1

            try:
                metrics = evaluate_plan(
                    case["domain_pddl"],
                    case["problem_pddl"],
                    response_text,
                    case["gold_steps"],
                    metadata=case.get("metadata"),
                    validate_arguments=validate_arguments,
                )
            except Exception as exc:  # noqa: BLE001
                metrics = _empty_metrics(
                    case["gold_steps"],
                    f"Evaluator error: {type(exc).__name__}: {exc}",
                )

            safe_model = _safe_model_name(model_name)
            raw_path = (
                raw_dir
                / safe_model
                / f"{variant['id']}__{task['topology_id']}__{task['config']}.txt"
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(response_text or "", encoding="utf-8")

            row = {
                "timestamp": timestamp,
                "model": model_name,
                "actual_model": actual_model,
                "variant": variant["id"],
                "variant_kind": variant["kind"],
                "topology_id": task["topology_id"],
                "config": task["config"],
                "task_path": case["task_path"],
                **_metrics_row(case["gold_steps"], metrics),
                "api_error": api_error,
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                "reasoning_tokens": usage["reasoning_tokens"],
                "cache_read_tokens": usage["cache_read_tokens"],
                "cache_write_tokens": usage["cache_write_tokens"],
                "api_cost_usd": usage["api_cost_usd"],
                "latency_sec": round(latency, 3),
                "prompt_chars": len(prompt),
                "response_chars": len(response_text),
                "raw_response_path": _repo_relative(raw_path, repo_root),
                "request_id": request_id,
            }
            _append_row(csv_path, row, write_header)
            write_header = False
            processed.add(key)
            rows.append(row)

            if log_this or api_error:
                print(
                    f"      strict={row['Executability']:.2f}/"
                    f"{row['Completeness']:.0f}/{row['Optimality']:.2f} "
                    f"forced={row['ForcedExecutability']:.2f}/"
                    f"{row['ForcedCompleteness']:.0f}/{row['ForcedOptimality']:.2f} "
                    f"forced_steps={row['ForcedSteps']} "
                    f"steps={row['llm_steps']}/{row['gold_steps']} "
                    f"tokens={row['input_tokens']}+{row['output_tokens']}"
                    + (f" api_error={api_error}" if api_error else "")
                )

    result = (
        pd.read_csv(csv_path)
        if csv_path.is_file()
        else pd.DataFrame(columns=RESULT_COLUMNS)
    )
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": run_scope,
        "models": models,
        "variants": [variant["id"] for variant in variants],
        "tasks_per_variant": {
            variant["id"]: len(tasks_by_variant[variant["id"]])
            for variant in variants
        },
        "total_tasks": len(task_plan),
        "new_rows": len(rows),
        "backfilled_rows": backfilled,
        "failed_api_calls": failed,
        "results_csv": _repo_relative(csv_path, repo_root),
    }
    if run_scope == "smoke":
        summary["tasks"] = smoke_tasks
    if not result.empty and "model" in result.columns:
        aggregate_columns = [
            column
            for column in [
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "Executability",
                "Completeness",
                "Optimality",
                "ForcedExecutability",
                "ForcedCompleteness",
                "ForcedOptimality",
                "ForcedSteps",
            ]
            if column in result.columns
        ]
        summary["by_model"] = (
            result.groupby("model")[aggregate_columns]
            .mean()
            .round(4)
            .to_dict(orient="index")
        )
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nCSV: {_repo_relative(csv_path, repo_root)}")
    print(f"JSON: {_repo_relative(summary_json, repo_root)}")
    return result

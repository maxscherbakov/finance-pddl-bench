"""Task discovery and loading for the LLM evaluation notebook.

The dataset layout is ``<variants_root>/<variant>/abstract/<topology>/<config>/``
with ``domain.pddl``, ``problem.pddl``, ``gold_plan.txt`` and an optional
``mapping.json``.  Every function receives the paths/config it needs, so the
notebook can keep its configuration variables while the logic lives here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from step_evalutor.metric_evalutor import extract_plan_actions

__all__ = [
    "task_dir",
    "read_optional_json",
    "load_task",
    "load_manifest",
    "discover_variant_tasks",
    "discover_variant_topologies",
    "selected_abstract_tasks",
    "build_abstract_gold_check_cases",
]


def task_dir(variants_root: Path, variant_id: str, task: dict[str, str]) -> Path:
    return (
        variants_root
        / variant_id
        / "abstract"
        / task["topology_id"]
        / task["config"]
    )


def read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Не удалось прочитать {path}: {exc}")
        return None
    return payload if isinstance(payload, dict) else None


def load_task(
    *,
    repo_root: Path,
    variants_root: Path,
    variants: list[dict[str, str]],
    variant_id: str,
    task: dict[str, str],
) -> dict[str, Any]:
    directory = task_dir(variants_root, variant_id, task)
    paths = {
        "domain": directory / "domain.pddl",
        "problem": directory / "problem.pddl",
        "gold_plan": directory / "gold_plan.txt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Не найдены файлы задачи: {missing}")

    domain_pddl = paths["domain"].read_text(encoding="utf-8")
    problem_pddl = paths["problem"].read_text(encoding="utf-8")
    gold_text = paths["gold_plan"].read_text(encoding="utf-8")
    gold_actions = extract_plan_actions(gold_text)
    return {
        "variant_id": variant_id,
        "variant_kind": next(v["kind"] for v in variants if v["id"] == variant_id),
        "topology_id": task["topology_id"],
        "config": task["config"],
        "task_path": str(directory.relative_to(repo_root)),
        "domain_pddl": domain_pddl,
        "problem_pddl": problem_pddl,
        "gold_text": gold_text,
        "gold_steps": len(gold_actions),
        "domain_chars": len(domain_pddl),
        "problem_chars": len(problem_pddl),
        # mapping.json помогает классификатору forced-ошибок, но не обязателен.
        "metadata": read_optional_json(directory / "mapping.json"),
    }


def load_manifest(variants_root: Path, variant_id: str) -> pd.DataFrame:
    path = variants_root / variant_id / "manifest.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def discover_variant_tasks(
    variants_root: Path, variant_id: str
) -> list[dict[str, str]]:
    """All topology/config pairs with built abstract files (RUN_SCOPE='all')."""
    frame = load_manifest(variants_root, variant_id)
    tasks: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    if not frame.empty:
        for row in frame.to_dict("records"):
            topology_id = str(row.get("topology_id", "")).strip()
            config = str(row.get("config", "")).strip()
            if not topology_id or not config or config == "nan":
                continue
            if str(row.get("status", "ok")) != "ok":
                continue
            if str(row.get("abstract_status", "ok")) != "ok":
                continue
            key = (topology_id, config)
            if key in seen:
                continue
            directory = task_dir(
                variants_root,
                variant_id,
                {"topology_id": topology_id, "config": config},
            )
            if not (directory / "domain.pddl").is_file():
                continue
            seen.add(key)
            tasks.append({
                "topology_id": topology_id,
                "config": config,
                "note": (
                    f"{row.get('family', '')}/{row.get('group', '')}, "
                    f"steps={row.get('steps_abstract', '?')}"
                ),
            })
        if tasks:
            return tasks

    # Fallback for a variant without manifest.csv: scan the directory tree.
    root = variants_root / variant_id / "abstract"
    if not root.is_dir():
        return tasks
    for topology_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for config_dir in sorted(path for path in topology_dir.iterdir() if path.is_dir()):
            if (config_dir / "domain.pddl").is_file():
                tasks.append({
                    "topology_id": topology_dir.name,
                    "config": config_dir.name,
                    "note": "discovered on disk",
                })
    return tasks


def discover_variant_topologies(
    variants_root: Path, variant_id: str, config: str
) -> list[dict[str, str]]:
    """One task per topology for RUN_SCOPE='topologies'."""
    frame = load_manifest(variants_root, variant_id)
    if not frame.empty and "topology_id" in frame.columns:
        topology_ids = sorted(
            str(value) for value in frame["topology_id"].dropna().unique()
        )
    else:
        root = variants_root / variant_id / "abstract"
        topology_ids = (
            sorted(path.name for path in root.iterdir() if path.is_dir())
            if root.is_dir()
            else []
        )

    tasks: list[dict[str, str]] = []
    for topology_id in topology_ids:
        directory = task_dir(
            variants_root,
            variant_id,
            {"topology_id": topology_id, "config": config},
        )
        chosen_config = config
        if not (directory / "domain.pddl").is_file():
            topology_root = variants_root / variant_id / "abstract" / topology_id
            available = sorted(
                path.name
                for path in topology_root.iterdir()
                if path.is_dir() and (path / "domain.pddl").is_file()
            ) if topology_root.is_dir() else []
            if not available:
                print(f"  ! пропуск {variant_id}/{topology_id}: нет собранной задачи")
                continue
            chosen_config = available[0]
            print(
                f"  ! {variant_id}/{topology_id}: нет config={config}, "
                f"беру {chosen_config}"
            )
        tasks.append({
            "topology_id": topology_id,
            "config": chosen_config,
            "note": f"one config per topology ({chosen_config})",
        })
    return tasks


def selected_abstract_tasks(
    *,
    run_scope: str,
    variant: dict[str, str],
    variants_root: Path,
    smoke_tasks: list[dict[str, str]],
    topology_config: str,
) -> list[dict[str, str]]:
    if run_scope == "smoke":
        return [dict(task) for task in smoke_tasks]
    if run_scope == "topologies":
        return discover_variant_topologies(
            variants_root, variant["id"], topology_config
        )
    if run_scope == "all":
        return discover_variant_tasks(variants_root, variant["id"])
    raise ValueError(
        f"RUN_SCOPE должен быть 'smoke', 'topologies' или 'all', получено {run_scope!r}"
    )


def build_abstract_gold_check_cases(
    *,
    run_scope: str,
    variants: list[dict[str, str]],
    tasks_by_variant: dict[str, list[dict[str, str]]],
    smoke_cases: list[dict[str, Any]],
    repo_root: Path,
    variants_root: Path,
) -> list[dict[str, Any]]:
    """Validate all smoke cases, or one task per topology outside smoke mode."""
    if run_scope == "smoke":
        return smoke_cases
    cases: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for variant in variants:
        for task in tasks_by_variant[variant["id"]]:
            key = (variant["id"], task["topology_id"])
            if key in seen:
                continue
            seen.add(key)
            cases.append(
                load_task(
                    repo_root=repo_root,
                    variants_root=variants_root,
                    variants=variants,
                    variant_id=variant["id"],
                    task=task,
                )
            )
    return cases

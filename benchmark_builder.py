"""Build the final financial PDDL benchmark.

The builder combines two decisions made after analysing the PlanBench runs:

* **Part 1 -- expansion grid.**  A full ``3 x 3 x 3 = 27`` grid over
  ``add_actions in {0, 5, 15}``, ``add_types in {0, 3, 7}`` and
  ``add_predicates in {0, 4, 8}``.
* **Part 2 -- filtered topologies.**  35 base tasks from
  ``data/planbench_data`` that remained informative after removing
  duplicate / context-breaking configurations.

For every selected cell the pipeline is::

    base topology -> process_task_folder -> apply_semantics_and_replan

The result is a resumable ``output/benchmark`` tree::

    output/benchmark/
        abstract/<topology_id>/<config_slug>/{domain.pddl,problem.pddl,gold_plan.txt}
        semantic/<topology_id>/<config_slug>/{domain.pddl,problem.pddl,gold_plan.txt,
                                             mapping.json,report.json}
        manifest.csv
        summary.json

The module is importable from ``main.ipynb`` and can also be run directly::

    python3 benchmark_builder.py --workers 4 --verify-planner sample
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import time
import traceback
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pddl_expander import process_task_folder  # noqa: E402
from semantic_mapper import (  # noqa: E402
    apply_semantics_and_replan,
    load_pack,
    validate_pack,
)
from semantic_validate import checks_passed, count_plan_steps  # noqa: E402

DATA_ROOT = os.path.join(REPO_ROOT, "data", "planbench_data")
DEFAULT_OUTPUT_ROOT = os.path.join(REPO_ROOT, "output", "benchmark")
PLANNER_DIR = os.path.join(REPO_ROOT, "downward")
PACK_PATH = os.path.join(REPO_ROOT, "packs", "finance_banking_v1.json")
SEED = 42
PLANNER_TIMEOUT = 300

ACTION_VALUES = (0, 5, 15)
TYPE_VALUES = (0, 3, 7)
PREDICATE_VALUES = (0, 4, 8)

# Configurations for which ``--verify-planner sample`` independently re-solves
# the themed task with Fast Downward: the ablation baseline and the hardest cell.
SAMPLE_VERIFY_CONFIGS = ("a00_t00_p00", "a15_t07_p08")


# ===========================================================================
# Part 1: expansion grid (27 cells)
# ===========================================================================

def config_slug(add_actions: int, add_types: int, add_predicates: int) -> str:
    """Stable, sortable slug for one expansion cell."""
    return f"a{add_actions:02d}_t{add_types:02d}_p{add_predicates:02d}"


def _build_expansion_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for add_actions in ACTION_VALUES:
        for add_types in TYPE_VALUES:
            for add_predicates in PREDICATE_VALUES:
                grid.append(
                    {
                        "config": config_slug(add_actions, add_types, add_predicates),
                        "add_actions": add_actions,
                        "add_types": add_types,
                        "add_predicates": add_predicates,
                    }
                )
    return grid


EXPANSION_GRID: List[Dict[str, Any]] = _build_expansion_grid()


# ===========================================================================
# Part 2: 35 filtered base topologies
# ===========================================================================

_SCENARIO_FAMILIES = (
    ("linear_without_semantic", "linear", "linear", "Linear / phases"),
    ("bottleneck_low_without_semantic", "bottleneck", "bottleneck_low", "Bottleneck"),
    ("bottleneck_high_without_semantic", "bottleneck", "bottleneck_high", "Bottleneck"),
    ("chain_low_without_semantic", "chain", "chain_low", "Chain"),
    ("chain_high_without_semantic", "chain", "chain_high", "Chain"),
    ("mesh_high_without_semantic", "mesh", "mesh_high", "Mesh"),
)

_GRAPH_LINKS = (
    "cross_sync_low",
    "cross_sync_high",
    "long_range_low",
    "long_range_high",
)


def _topology(
    topology_id: str,
    rel_path: str,
    family: str,
    group: str,
    description: str,
    **params: Any,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "topology_id": topology_id,
        "rel_path": rel_path,
        "family": family,
        "group": group,
        "description": description,
        "actions_per_phase": None,
        "branches": None,
        "depth": None,
        "node_branches": None,
        "link_mode": None,
    }
    entry.update(params)
    return entry


def _build_topologies() -> List[Dict[str, Any]]:
    topologies: List[Dict[str, Any]] = []

    # 24 scenarios: linear, bottleneck low/high, chain low/high, mesh high
    # for 20/60 actions per phase and 5/20 branches.
    for action_dir in ("20_actions_in_phase", "60_actions_in_phase"):
        actions = int(action_dir.split("_", 1)[0])
        for family_dir, family, prefix, group in _SCENARIO_FAMILIES:
            for branch_dir in ("branches_5", "branches_20"):
                branches = int(branch_dir.split("_", 1)[1])
                topologies.append(
                    _topology(
                        topology_id=f"{prefix}_{actions}_b{branches}",
                        rel_path=(
                            "experiment_scenarios_3_phases/"
                            f"{action_dir}/{family_dir}/{branch_dir}"
                        ),
                        family=family,
                        group=group,
                        description=(
                            f"{group}: {actions} actions per phase, "
                            f"{branches} branches"
                        ),
                        actions_per_phase=actions,
                        branches=branches,
                    )
                )

    # 4 plain graph/tree cells: depth 3/5 x node branching 2/4.
    for depth in (3, 5):
        for node_branches in (2, 4):
            topologies.append(
                _topology(
                    topology_id=f"graph_d{depth}_b{node_branches}",
                    rel_path=(
                        f"experiment_graph/depth_{depth}/"
                        f"node_branches_{node_branches}"
                    ),
                    family="graph",
                    group="Graph / Tree",
                    description=(
                        f"DAG/tree: depth {depth}, node branching "
                        f"{node_branches}"
                    ),
                    depth=depth,
                    node_branches=node_branches,
                )
            )

    # 4 graph cells with different edge semantics at the depth-5 boundary.
    for link_mode in _GRAPH_LINKS:
        topologies.append(
            _topology(
                topology_id=f"graph_d5_b4_{link_mode}",
                rel_path=(
                    "experiment_graph/depth_5/"
                    f"node_branches_4_{link_mode}"
                ),
                family="graph_sync",
                group="Graph + Sync",
                description=(
                    "depth 5 / node branches 4 with "
                    f"{link_mode.replace('_', ' ')} edges"
                ),
                depth=5,
                node_branches=4,
                link_mode=link_mode,
            )
        )

    # 3 specific patterns called out by the filtering analysis.
    topologies.extend(
        [
            _topology(
                topology_id="producer_consumer_b5_cycles3",
                rel_path=(
                    "experiment_producer_consumer/"
                    "branches_5_cycles_3"
                ),
                family="producer_consumer",
                group="Producer / Consumer",
                description="producer/consumer, 5 branches, 3 cycles",
                branches=5,
            ),
            _topology(
                topology_id="cycles_b20_battery_low",
                rel_path=(
                    "experiment_cycles_linear/"
                    "branches_20_cyclic_battery_low"
                ),
                family="cycles",
                group="Cycles: Battery",
                description="cyclic battery_low, 20 branches (299-step plan)",
                branches=20,
            ),
            _topology(
                topology_id="cycles_b20_loc_high",
                rel_path=(
                    "experiment_cycles_linear/"
                    "branches_20_cyclic_loc_high"
                ),
                family="cycles",
                group="Cycles: Location",
                description="cyclic loc_high, 20 branches (202-step plan)",
                branches=20,
            ),
        ]
    )

    return topologies


TOPOLOGIES: List[Dict[str, Any]] = _build_topologies()


def validate_topologies(
    topologies: Sequence[Dict[str, Any]] = TOPOLOGIES,
    data_root: str = DATA_ROOT,
) -> List[str]:
    """Return human-readable problems with the topology registry."""
    problems: List[str] = []
    seen: Set[str] = set()
    required_files = ("domain.pddl", "problem.pddl", "gold_plan.txt")

    for topology in topologies:
        topology_id = topology["topology_id"]
        if topology_id in seen:
            problems.append(f"duplicate topology id: {topology_id}")
        seen.add(topology_id)

        source = os.path.join(data_root, topology["rel_path"])
        if not os.path.isdir(source):
            problems.append(f"{topology_id}: missing source directory {source}")
            continue
        for name in required_files:
            if not os.path.isfile(os.path.join(source, name)):
                problems.append(f"{topology_id}: missing {name} in {source}")
    return problems


# ===========================================================================
# Small file helpers
# ===========================================================================

def _read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _file_nonempty(path: str) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _plan_file_steps(path: str) -> int:
    text = _read_text(path)
    return count_plan_steps(text) if text else 0


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, path)


# ===========================================================================
# Readiness and resume checks
# ===========================================================================

def _abstract_ready(directory: str) -> bool:
    return (
        _file_nonempty(os.path.join(directory, "domain.pddl"))
        and _file_nonempty(os.path.join(directory, "problem.pddl"))
        and _plan_file_steps(os.path.join(directory, "gold_plan.txt")) > 0
    )


def _semantic_ready(
    directory: str,
    pack: Dict[str, Any],
    require_verify: bool,
) -> bool:
    if not _abstract_ready(directory):
        return False
    if not _file_nonempty(os.path.join(directory, "mapping.json")):
        return False

    report = _load_json(os.path.join(directory, "report.json"))
    if not report or report.get("status") != "ok":
        return False
    if str(report.get("pack_id")) != str(pack.get("pack_id")):
        return False
    if str(report.get("pack_version")) != str(pack.get("version")):
        return False

    details = (
        report.get("checks", {}).get("V6_plan", {}).get("details", {})
    )
    if int(details.get("steps_after") or 0) <= 0:
        return False
    if require_verify:
        planner = details.get("planner") or {}
        if not planner.get("success"):
            return False
        if planner.get("steps") != details.get("steps_before"):
            return False
    return True


def _latest_mtime(paths: Iterable[str]) -> float:
    stamps = []
    for path in paths:
        try:
            stamps.append(os.path.getmtime(path))
        except OSError:
            pass
    return max(stamps) if stamps else 0.0


def _semantic_is_fresh(abstract_dir: str, semantic_dir: str) -> bool:
    """A semantic folder is stale when its source abstract folder is newer."""
    abstract_mtime = _latest_mtime(
        os.path.join(abstract_dir, name)
        for name in ("domain.pddl", "problem.pddl", "gold_plan.txt")
    )
    semantic_mtime = _latest_mtime(
        os.path.join(semantic_dir, name)
        for name in (
            "domain.pddl",
            "problem.pddl",
            "gold_plan.txt",
            "mapping.json",
            "report.json",
        )
    )
    return semantic_mtime >= abstract_mtime


def _semantic_row(directory: str) -> Dict[str, Any]:
    """Extract manifest fields from an already valid semantic folder."""
    report = _load_json(os.path.join(directory, "report.json")) or {}
    checks = report.get("checks", {})
    details = checks.get("V6_plan", {}).get("details", {})
    planner = details.get("planner") or {}
    passed = checks_passed(report)
    total = len(checks) or 6
    return {
        "semantic_status": "cached",
        "checks_passed": f"{passed}/{total}",
        "steps_semantic": details.get("steps_after", ""),
        "semantic_seconds": 0.0,
        "planner_verified": bool(planner),
        "planner_success": planner.get("success", ""),
        "planner_steps": planner.get("steps", ""),
        "semantic_error": "",
    }


# ===========================================================================
# Worker: expansion
# ===========================================================================

def _expand_one(task: Dict[str, Any]) -> Dict[str, Any]:
    abstract_dir = os.path.join(
        task["abstract_root"], task["topology_id"], task["config"]
    )
    result: Dict[str, Any] = {
        "topology_id": task["topology_id"],
        "config": task["config"],
        "expand_status": "failed",
        "steps_abstract": "",
        "expander_seconds": 0.0,
        "timeout": "",
        "fallback_used": "",
        "expand_error": "",
    }

    if not task["force"] and _abstract_ready(abstract_dir):
        result.update(
            {
                "expand_status": "cached",
                "steps_abstract": _plan_file_steps(
                    os.path.join(abstract_dir, "gold_plan.txt")
                ),
            }
        )
        return result

    shutil.rmtree(abstract_dir, ignore_errors=True)
    started = time.time()
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            planned = process_task_folder(
                input_folder=task["source"],
                output_folder=os.path.join(
                    task["abstract_root"], task["topology_id"]
                ),
                targets=task["targets"],
                planner_dir=task["planner_dir"],
                seed=task["seed"],
                suffix=task["config"],
                debug=False,
                planner_timeout=task["planner_timeout"],
            )

        if not planned.get("success") and planned.get("error"):
            raise RuntimeError(planned["error"])

        if not _abstract_ready(abstract_dir):
            raise RuntimeError(
                "planner produced no non-empty gold_plan.txt"
            )

        payload = {
            "topology_id": task["topology_id"],
            "config": task["config"],
            "targets": task["targets"],
            "success": bool(planned.get("success")),
            "steps": _plan_file_steps(
                os.path.join(abstract_dir, "gold_plan.txt")
            ),
            "timeout": bool(planned.get("timeout", False)),
            "fallback_used": bool(planned.get("fallback_used", False)),
            "primary": planned.get("primary"),
            "seconds": round(time.time() - started, 3),
        }
        _atomic_write_json(
            os.path.join(abstract_dir, "expander_result.json"), payload
        )

        result.update(
            {
                "expand_status": "ok",
                "steps_abstract": payload["steps"],
                "timeout": payload["timeout"],
                "fallback_used": payload["fallback_used"],
            }
        )
    except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the run
        shutil.rmtree(abstract_dir, ignore_errors=True)
        tail = buffer.getvalue().strip().splitlines()[-4:]
        result["expand_error"] = (
            f"{type(exc).__name__}: {exc}"
            + (f" | log: {' / '.join(tail)}" if tail else "")
        )

    result["expander_seconds"] = round(time.time() - started, 3)
    return result


# ===========================================================================
# Worker: semantic grounding
# ===========================================================================

def _semantic_one(task: Dict[str, Any]) -> Dict[str, Any]:
    abstract_dir = os.path.join(
        task["abstract_root"], task["topology_id"], task["config"]
    )
    semantic_dir = os.path.join(
        task["semantic_root"], task["topology_id"], task["config"]
    )
    result: Dict[str, Any] = {
        "topology_id": task["topology_id"],
        "config": task["config"],
        "semantic_status": "failed",
        "checks_passed": "",
        "steps_semantic": "",
        "semantic_seconds": 0.0,
        "planner_verified": False,
        "planner_success": "",
        "planner_steps": "",
        "semantic_error": "",
    }

    if not _abstract_ready(abstract_dir):
        result["semantic_error"] = "abstract artifacts are missing"
        return result

    if (
        not task["force"]
        and _semantic_is_fresh(abstract_dir, semantic_dir)
        and _semantic_ready(
            semantic_dir, task["pack"], task["verify_planner"]
        )
    ):
        result.update(_semantic_row(semantic_dir))
        return result

    shutil.rmtree(semantic_dir, ignore_errors=True)
    started = time.time()
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            grounded = apply_semantics_and_replan(
                folder_path=abstract_dir,
                output_path=semantic_dir,
                planner_dir=task["planner_dir"],
                seed=task["seed"],
                pack_path=task["pack_path"],
                verify_planner=task["verify_planner"],
            )
        if grounded is None:
            raise RuntimeError("semantic mapper skipped the instance")

        report = grounded.get("report", {})
        checks = report.get("checks", {})
        details = checks.get("V6_plan", {}).get("details", {})
        planner = details.get("planner") or {}
        passed = checks_passed(report)
        total = len(checks) or 6
        failed_checks = [
            name for name, check in checks.items()
            if check.get("status") != "ok"
        ]
        status = "ok" if report.get("status") == "ok" else "failed"

        result.update(
            {
                "semantic_status": status,
                "checks_passed": f"{passed}/{total}",
                "steps_semantic": details.get("steps_after", ""),
                "planner_verified": bool(planner),
                "planner_success": planner.get("success", ""),
                "planner_steps": planner.get("steps", ""),
                "semantic_error": (
                    ""
                    if status == "ok"
                    else "failed checks: " + ", ".join(failed_checks)
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        tail = buffer.getvalue().strip().splitlines()[-4:]
        result["semantic_error"] = (
            f"{type(exc).__name__}: {exc}"
            + (f" | log: {' / '.join(tail)}" if tail else "")
        )

    result["semantic_seconds"] = round(time.time() - started, 3)
    return result


# ===========================================================================
# Manifest
# ===========================================================================

MANIFEST_FIELDS = [
    "topology_id",
    "family",
    "group",
    "source",
    "source_steps",
    "config",
    "add_actions",
    "add_types",
    "add_predicates",
    "status",
    "expand_status",
    "steps_abstract",
    "expander_seconds",
    "timeout",
    "fallback_used",
    "semantic_status",
    "checks_passed",
    "steps_semantic",
    "semantic_seconds",
    "planner_verified",
    "planner_success",
    "planner_steps",
    "expand_error",
    "semantic_error",
    "abstract_dir",
    "semantic_dir",
]

_STATUS_DEFAULTS = {
    "status": "pending",
    "expand_status": "pending",
    "steps_abstract": "",
    "expander_seconds": "",
    "timeout": "",
    "fallback_used": "",
    "semantic_status": "pending",
    "checks_passed": "",
    "steps_semantic": "",
    "semantic_seconds": "",
    "planner_verified": "",
    "planner_success": "",
    "planner_steps": "",
    "expand_error": "",
    "semantic_error": "",
}


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, REPO_ROOT)
    except ValueError:
        return path


def _base_row(
    topology: Dict[str, Any],
    config: Dict[str, Any],
    source_steps: int,
    abstract_dir: str,
    semantic_dir: str,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "topology_id": topology["topology_id"],
        "family": topology["family"],
        "group": topology["group"],
        "source": topology["rel_path"],
        "source_steps": source_steps,
        "config": config["config"],
        "add_actions": config["add_actions"],
        "add_types": config["add_types"],
        "add_predicates": config["add_predicates"],
        "abstract_dir": _rel(abstract_dir),
        "semantic_dir": _rel(semantic_dir),
    }
    row.update(_STATUS_DEFAULTS)
    return row


def _normalise_row(row: Dict[str, Any]) -> Dict[str, str]:
    normalised: Dict[str, str] = {}
    for field in MANIFEST_FIELDS:
        value = row.get(field, "")
        if value is None:
            value = ""
        elif isinstance(value, bool):
            value = "True" if value else "False"
        normalised[field] = str(value)
    return normalised


def _load_manifest(path: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            topology_id = row.get("topology_id", "")
            config = row.get("config", "")
            if topology_id and config:
                rows[(topology_id, config)] = row
    return rows


def _write_manifest(
    path: str, rows: Dict[Tuple[str, str], Dict[str, Any]]
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(_normalise_row(rows[key]))
    os.replace(tmp_path, path)


def _overall_status(row: Dict[str, Any]) -> str:
    expand_status = row.get("expand_status")
    semantic_status = row.get("semantic_status")
    if expand_status not in ("ok", "cached"):
        return "failed" if expand_status == "failed" else "pending"
    if semantic_status in ("ok", "cached"):
        return "ok"
    if semantic_status == "failed":
        return "failed"
    if semantic_status == "skipped":
        return "expanded"
    return "pending"


# ===========================================================================
# Verification policy
# ===========================================================================

def _verify_required(mode: Any, config: str) -> bool:
    if mode is True:
        return True
    if mode is False or mode is None:
        return False
    if isinstance(mode, str):
        value = mode.lower()
        if value == "all":
            return True
        if value == "none":
            return False
        if value == "sample":
            return config in SAMPLE_VERIFY_CONFIGS
        raise ValueError(f"unknown verify_planner mode: {mode!r}")
    if isinstance(mode, (list, tuple, set, frozenset)):
        return config in set(mode)
    raise ValueError(f"unknown verify_planner mode: {mode!r}")


# ===========================================================================
# Parallel execution
# ===========================================================================

def _execute_jobs(
    worker: Any,
    tasks: Sequence[Dict[str, Any]],
    workers: int,
    label: str,
    progress_every: int,
    phase: str,
) -> List[Dict[str, Any]]:
    total = len(tasks)
    if total == 0:
        return []

    def failed(task: Dict[str, Any], message: str) -> Dict[str, Any]:
        result = {
            "topology_id": task["topology_id"],
            "config": task["config"],
        }
        if phase == "expand":
            result.update(
                {
                    "expand_status": "failed",
                    "steps_abstract": "",
                    "expander_seconds": 0.0,
                    "expand_error": message,
                }
            )
        else:
            result.update(
                {
                    "semantic_status": "failed",
                    "checks_passed": "",
                    "steps_semantic": "",
                    "semantic_seconds": 0.0,
                    "semantic_error": message,
                }
            )
        return result

    def report(result: Dict[str, Any], index: int) -> None:
        if progress_every <= 0:
            return
        status = result.get(
            "expand_status" if phase == "expand" else "semantic_status"
        )
        seconds = result.get(
            "expander_seconds" if phase == "expand" else "semantic_seconds",
            0.0,
        )
        failed_job = status == "failed"
        if index % progress_every and index != total and not failed_job:
            return
        print(
            f"[{label} {index}/{total}] "
            f"{result['topology_id']}/{result['config']} -> {status} "
            f"({seconds}s)"
        )

    results: List[Dict[str, Any]] = []

    if workers <= 1:
        for index, task in enumerate(tasks, 1):
            result = worker(task)
            results.append(result)
            report(result, index)
        return results

    from concurrent.futures import ProcessPoolExecutor, as_completed

    # ``fork`` keeps the builder usable from a Jupyter cell (where the
    # ``__main__`` module has no importable file path) and on Linux in general.
    try:
        import multiprocessing

        mp_context = multiprocessing.get_context("fork")
    except (ImportError, ValueError):  # pragma: no cover - non-POSIX fallback
        mp_context = None

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp_context
    ) as executor:
        futures = {
            executor.submit(worker, task): task for task in tasks
        }
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = failed(
                    task, f"{type(exc).__name__}: {exc}"
                )
            results.append(result)
            report(result, index)
    return results


# ===========================================================================
# Public builder
# ===========================================================================

def _matches_only(topology_id: str, only: Any) -> bool:
    """Exact match, or a prefix when the selector ends with ``*``."""
    if not only:
        return True
    items = [only] if isinstance(only, str) else list(only)
    for item in items:
        selector = str(item)
        if selector.endswith("*"):
            if topology_id.startswith(selector[:-1]):
                return True
        elif topology_id == selector:
            return True
    return False


def build_dataset(
    *,
    source_root: str = DATA_ROOT,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    topologies: Optional[Sequence[Dict[str, Any]]] = None,
    configs: Optional[Sequence[Dict[str, Any]]] = None,
    workers: int = 1,
    force_expand: bool = False,
    force_semantic: bool = False,
    verify_planner: Any = "none",
    planner_dir: str = PLANNER_DIR,
    pack_path: Optional[str] = PACK_PATH,
    seed: int = SEED,
    planner_timeout: int = PLANNER_TIMEOUT,
    only: Optional[Any] = None,
    limit: Optional[int] = None,
    skip_expand: bool = False,
    skip_semantic: bool = False,
    progress_every: int = 10,
) -> Dict[str, Any]:
    """Build the final benchmark (or a filtered slice of it).

    ``verify_planner`` accepts ``"none"``, ``"sample"``, ``"all"`` or an
    explicit iterable of config slugs.  ``sample`` independently re-solves the
    baseline and the maximal ``a15_t07_p08`` cell for every topology.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")

    selected_topologies = list(topologies) if topologies is not None else list(TOPOLOGIES)
    selected_configs = list(configs) if configs is not None else list(EXPANSION_GRID)

    topology_problems = validate_topologies(selected_topologies, source_root)
    if topology_problems:
        raise ValueError(
            "invalid topology selection:\n  - " + "\n  - ".join(topology_problems)
        )
    if not selected_configs:
        raise ValueError("configs must not be empty")

    config_slugs = [config["config"] for config in selected_configs]
    duplicate_configs = {
        slug for slug in config_slugs if config_slugs.count(slug) > 1
    }
    if duplicate_configs:
        raise ValueError(f"duplicate config slugs: {sorted(duplicate_configs)}")

    pack = load_pack(pack_path)
    pack_problems = validate_pack(pack)
    if pack_problems:
        raise ValueError(
            "invalid semantic pack:\n  - " + "\n  - ".join(pack_problems)
        )

    selected_topologies = [
        topology for topology in selected_topologies
        if _matches_only(topology["topology_id"], only)
    ]
    if not selected_topologies:
        raise ValueError(f"no topology matches only={only!r}")

    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = [
        (topology, config)
        for topology in selected_topologies
        for config in selected_configs
    ]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        pairs = pairs[:limit]

    output_root = os.path.abspath(output_root)
    abstract_root = os.path.join(output_root, "abstract")
    semantic_root = os.path.join(output_root, "semantic")
    manifest_path = os.path.join(output_root, "manifest.csv")
    is_full_matrix = (
        only is None
        and limit is None
        and len(selected_topologies) == len(TOPOLOGIES)
        and len(selected_configs) == len(EXPANSION_GRID)
    )
    summary_path = os.path.join(
        output_root, "summary.json" if is_full_matrix else "summary_partial.json"
    )
    os.makedirs(output_root, exist_ok=True)

    print(
        f"[build] topologies={len(selected_topologies)} "
        f"configs={len(selected_configs)} cells={len(pairs)} "
        f"workers={workers}"
    )
    print(f"[build] output: {output_root}")

    rows = _load_manifest(manifest_path)
    selected_keys: List[Tuple[str, str]] = []

    for topology, config in pairs:
        key = (topology["topology_id"], config["config"])
        selected_keys.append(key)
        source_dir = os.path.join(source_root, topology["rel_path"])
        abstract_dir = os.path.join(
            abstract_root, topology["topology_id"], config["config"]
        )
        semantic_dir = os.path.join(
            semantic_root, topology["topology_id"], config["config"]
        )
        row = _base_row(
            topology,
            config,
            _plan_file_steps(os.path.join(source_dir, "gold_plan.txt")),
            abstract_dir,
            semantic_dir,
        )
        existing = rows.get(key, {})
        for field, value in existing.items():
            if field in MANIFEST_FIELDS and value not in ("", None):
                row[field] = value
        rows[key] = row

    # A full-matrix run owns the manifest; debug slices keep unrelated rows.
    if only is None and limit is None:
        allowed = set(selected_keys)
        rows = {
            key: row for key, row in rows.items() if key in allowed
        }

    # ---------------------------------------------------------------
    # Phase 1: structural expansion
    # ---------------------------------------------------------------
    expand_tasks: List[Dict[str, Any]] = []
    for topology, config in pairs:
        key = (topology["topology_id"], config["config"])
        abstract_dir = os.path.join(
            abstract_root, topology["topology_id"], config["config"]
        )
        if skip_expand:
            if _abstract_ready(abstract_dir):
                rows[key].update(
                    {
                        "expand_status": "cached",
                        "steps_abstract": _plan_file_steps(
                            os.path.join(abstract_dir, "gold_plan.txt")
                        ),
                        "expand_error": "",
                    }
                )
            else:
                rows[key].update(
                    {
                        "expand_status": "failed",
                        "expand_error": "abstract artifacts are missing",
                    }
                )
            continue

        if not force_expand and _abstract_ready(abstract_dir):
            rows[key].update(
                {
                    "expand_status": "cached",
                    "steps_abstract": _plan_file_steps(
                        os.path.join(abstract_dir, "gold_plan.txt")
                    ),
                    "expand_error": "",
                }
            )
            continue

        source_dir = os.path.join(source_root, topology["rel_path"])
        expand_tasks.append(
            {
                "topology_id": topology["topology_id"],
                "config": config["config"],
                "source": source_dir,
                "targets": {
                    "add_actions": config["add_actions"],
                    "add_types": config["add_types"],
                    "add_predicates": config["add_predicates"],
                },
                "abstract_root": abstract_root,
                "planner_dir": planner_dir,
                "seed": seed,
                "planner_timeout": planner_timeout,
                "force": force_expand,
            }
        )

    _write_manifest(manifest_path, rows)
    if expand_tasks:
        for result in _execute_jobs(
            _expand_one,
            expand_tasks,
            workers,
            label="expand",
            progress_every=progress_every,
            phase="expand",
        ):
            key = (result["topology_id"], result["config"])
            rows[key].update(result)
            rows[key]["status"] = _overall_status(rows[key])
            _write_manifest(manifest_path, rows)

    # ---------------------------------------------------------------
    # Phase 2: semantic grounding and V1-V6 validation
    # ---------------------------------------------------------------
    semantic_tasks: List[Dict[str, Any]] = []
    for topology, config in pairs:
        key = (topology["topology_id"], config["config"])
        row = rows[key]
        row["status"] = _overall_status(row)

        if row.get("expand_status") not in ("ok", "cached"):
            row["semantic_status"] = "skipped"
            row["semantic_error"] = "abstract stage failed"
            continue
        if skip_semantic:
            row["semantic_status"] = "skipped"
            continue

        require_verify = _verify_required(
            verify_planner, config["config"]
        )
        abstract_dir = os.path.join(
            abstract_root, topology["topology_id"], config["config"]
        )
        semantic_dir = os.path.join(
            semantic_root, topology["topology_id"], config["config"]
        )
        if (
            not force_semantic
            and _semantic_is_fresh(abstract_dir, semantic_dir)
            and _semantic_ready(semantic_dir, pack, require_verify)
        ):
            row.update(_semantic_row(semantic_dir))
            continue
        semantic_tasks.append(
            {
                "topology_id": topology["topology_id"],
                "config": config["config"],
                "abstract_root": abstract_root,
                "semantic_root": semantic_root,
                "planner_dir": planner_dir,
                "seed": seed,
                "pack_path": pack_path,
                "pack": pack,
                "verify_planner": require_verify,
                "force": force_semantic,
            }
        )

    _write_manifest(manifest_path, rows)
    if semantic_tasks:
        for result in _execute_jobs(
            _semantic_one,
            semantic_tasks,
            workers,
            label="semantic",
            progress_every=progress_every,
            phase="semantic",
        ):
            key = (result["topology_id"], result["config"])
            rows[key].update(result)
            rows[key]["status"] = _overall_status(rows[key])
            _write_manifest(manifest_path, rows)

    for key in selected_keys:
        rows[key]["status"] = _overall_status(rows[key])
    _write_manifest(manifest_path, rows)

    summary = _summarise(
        rows=rows,
        selected_keys=selected_keys,
        selected_topologies=selected_topologies,
        selected_configs=selected_configs,
        selected_pairs=len(pairs),
        output_root=output_root,
        manifest_path=manifest_path,
        pack=pack,
        verify_planner=verify_planner,
        source_root=source_root,
        skip_expand=skip_expand,
        skip_semantic=skip_semantic,
        scope="full" if is_full_matrix else "slice",
        summary_path=summary_path,
    )
    _atomic_write_json(summary_path, summary)
    return summary


def _counter(items: Iterable[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        key = str(item)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _summarise(
    *,
    rows: Dict[Tuple[str, str], Dict[str, Any]],
    selected_keys: Sequence[Tuple[str, str]],
    selected_topologies: Sequence[Dict[str, Any]],
    selected_configs: Sequence[Dict[str, Any]],
    selected_pairs: int,
    output_root: str,
    manifest_path: str,
    pack: Dict[str, Any],
    verify_planner: Any,
    source_root: str,
    skip_expand: bool,
    skip_semantic: bool,
    scope: str,
    summary_path: str,
) -> Dict[str, Any]:
    selected_rows = [rows[key] for key in selected_keys]
    statuses = _counter(row.get("status", "pending") for row in selected_rows)

    failures: List[Dict[str, str]] = []
    plan_lengths: Dict[str, Set[int]] = {}
    semantic_plan_lengths: Dict[str, Set[int]] = {}
    for row in selected_rows:
        if row.get("status") not in ("ok", "expanded"):
            stage = (
                "expand"
                if row.get("expand_status") not in ("ok", "cached")
                else "semantic"
            )
            failures.append(
                {
                    "topology_id": str(row.get("topology_id", "")),
                    "config": str(row.get("config", "")),
                    "stage": stage,
                    "error": str(
                        row.get("expand_error")
                        or row.get("semantic_error")
                        or row.get("status")
                    ),
                }
            )
        topology_id = str(row.get("topology_id", ""))
        try:
            steps = int(row.get("steps_abstract") or 0)
        except (TypeError, ValueError):
            steps = 0
        if steps:
            plan_lengths.setdefault(topology_id, set()).add(steps)
        try:
            semantic_steps = int(row.get("steps_semantic") or 0)
        except (TypeError, ValueError):
            semantic_steps = 0
        if semantic_steps:
            semantic_plan_lengths.setdefault(topology_id, set()).add(
                semantic_steps
            )

    by_family: Dict[str, Dict[str, int]] = {}
    for row in selected_rows:
        family = str(row.get("family", ""))
        bucket = by_family.setdefault(family, {})
        status = str(row.get("status", "pending"))
        bucket[status] = bucket.get(status, 0) + 1

    by_config: Dict[str, Dict[str, int]] = {}
    for row in selected_rows:
        config = str(row.get("config", ""))
        bucket = by_config.setdefault(config, {})
        status = str(row.get("status", "pending"))
        bucket[status] = bucket.get(status, 0) + 1

    inconsistent_lengths = {
        topology_id: sorted(lengths)
        for topology_id, lengths in plan_lengths.items()
        if len(lengths) > 1
    }
    semantic_length_mismatches = {
        topology_id: sorted(lengths)
        for topology_id, lengths in semantic_plan_lengths.items()
        if len(lengths) > 1
    }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scope": scope,
        "source_root": os.path.abspath(source_root),
        "output_root": output_root,
        "manifest_path": manifest_path,
        "summary_path": summary_path,
        "pack_id": pack.get("pack_id"),
        "pack_version": pack.get("version"),
        "verify_planner": (
            list(verify_planner)
            if isinstance(verify_planner, (list, tuple, set, frozenset))
            else verify_planner
        ),
        "skip_expand": skip_expand,
        "skip_semantic": skip_semantic,
        "topology_count": len(selected_topologies),
        "config_count": len(selected_configs),
        "expected_tasks": len(selected_topologies) * len(selected_configs),
        "selected_tasks": selected_pairs,
        "manifest_rows": len(rows),
        "status_counts": statuses,
        "by_family": by_family,
        "by_config": by_config,
        "plan_lengths_by_topology": {
            topology_id: sorted(lengths)
            for topology_id, lengths in sorted(plan_lengths.items())
        },
        "semantic_plan_lengths_by_topology": {
            topology_id: sorted(lengths)
            for topology_id, lengths in sorted(
                semantic_plan_lengths.items()
            )
        },
        "inconsistent_plan_lengths": inconsistent_lengths,
        "inconsistent_semantic_plan_lengths": semantic_length_mismatches,
        "failures": failures,
    }


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 35 x 27 final PDDL benchmark"
    )
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-root", default=DATA_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-planner", default="none")
    parser.add_argument("--planner-dir", default=PLANNER_DIR)
    parser.add_argument("--pack", default=PACK_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--planner-timeout", type=int, default=PLANNER_TIMEOUT)
    parser.add_argument("--only", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-expand", action="store_true")
    parser.add_argument("--force-semantic", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-expand", action="store_true")
    parser.add_argument("--skip-semantic", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    force_expand = args.force_expand or args.force
    force_semantic = args.force_semantic or args.force
    try:
        summary = build_dataset(
            source_root=args.source_root,
            output_root=args.output_root,
            workers=args.workers,
            force_expand=force_expand,
            force_semantic=force_semantic,
            verify_planner=args.verify_planner,
            planner_dir=args.planner_dir,
            pack_path=args.pack,
            seed=args.seed,
            planner_timeout=args.planner_timeout,
            only=args.only,
            limit=args.limit,
            skip_expand=args.skip_expand,
            skip_semantic=args.skip_semantic,
            progress_every=args.progress_every,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[CONFIG] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2

    print(json.dumps(summary["status_counts"], ensure_ascii=False))
    if summary["failures"]:
        print(f"failures: {len(summary['failures'])}", file=sys.stderr)
        for failure in summary["failures"][:20]:
            print(
                f"  {failure['topology_id']}/{failure['config']}: "
                f"{failure['error']}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

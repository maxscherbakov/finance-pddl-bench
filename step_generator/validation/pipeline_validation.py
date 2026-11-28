#!/usr/bin/env python3
"""End-to-end validation of the expander + semantic mapper pipeline.

Implements ``spec/changes/full_pipeline_validation.md``:

    data/planbench_data -> process_task_folder -> semantic run -> Fast Downward

Usage
-----
    python3 validation/pipeline_validation.py --level all --workers 8
    python3 validation/pipeline_validation.py --level A --limit 3
    python3 validation/pipeline_validation.py --only experiment_graph/depth_3/node_branches_2

Results are written to ``output/validation``:
``summary.csv``, ``failures.json``, ``summary.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from step_generator.downward_utils import run_fast_downward  # noqa: E402
from step_generator.pddl_expander import process_task_folder  # noqa: E402
from step_generator.semantic_mapper import (  # noqa: E402
    invert_mapping,
    load_pack,
    process_instance,
    rename_plan,
    run as run_semantics,
)
from pddl_parser import parse_pddl  # noqa: E402

from step_generator.validation.semantic_checks import (  # noqa: E402
    parse_plan as parse_plan_steps,
    run_semantic_checks,
)

DATA_ROOT = os.path.join(REPO_ROOT, "data", "planbench_data")
OUTPUT_ROOT = os.path.join(REPO_ROOT, "output", "validation")
PLANNER_DIR = os.path.join(REPO_ROOT, "downward")
SEED = 42
PLANNER_TIMEOUT = 300

CONFIGS: Dict[str, Dict[str, int]] = {
    "base":       {"add_actions": 0,  "add_types": 0, "add_predicates": 0},
    "acts_5":     {"add_actions": 5,  "add_types": 0, "add_predicates": 0},
    "types_7":    {"add_actions": 0,  "add_types": 7, "add_predicates": 0},
    "preds_8":    {"add_actions": 0,  "add_types": 0, "add_predicates": 8},
    "combo_max":  {"add_actions": 15, "add_types": 7, "add_predicates": 8},
    "min_1_1_1":  {"add_actions": 1,  "add_types": 1, "add_predicates": 1},
    "acts_1":     {"add_actions": 1,  "add_types": 0, "add_predicates": 0},
    "acts_3":     {"add_actions": 3,  "add_types": 0, "add_predicates": 0},
    "types_1":    {"add_actions": 0,  "add_types": 1, "add_predicates": 0},
    "types_3":    {"add_actions": 0,  "add_types": 3, "add_predicates": 0},
    "preds_1":    {"add_actions": 0,  "add_types": 0, "add_predicates": 1},
    "preds_20":   {"add_actions": 0,  "add_types": 0, "add_predicates": 20},
    "acts_types": {"add_actions": 5,  "add_types": 7, "add_predicates": 0},
    "acts_preds": {"add_actions": 5,  "add_types": 0, "add_predicates": 8},
    "types_preds": {"add_actions": 0, "add_types": 7, "add_predicates": 8},
}

LEVEL_A_CONFIGS = ["base", "acts_5", "types_7", "preds_8", "combo_max"]
LEVEL_B_CONFIGS = [
    "min_1_1_1", "acts_1", "acts_3", "types_1", "types_3",
    "preds_1", "preds_20", "acts_types", "acts_preds", "types_preds",
]
LEVEL_C_CONFIGS = ["combo_max", "acts_5"]

SUMMARY_COLUMNS = [
    "topology", "family", "config", "instance", "levels",
    "expander_ok", "expander_steps", "semantic_ok", "checks_passed",
    "direct_plan_match", "plan_length_match", "inverse_plan_match",
    "planner_ok", "planner_steps", "optimal_match", "leaks", "lint_warnings",
    "seconds", "error", "p2_issues", "p3_issues",
]


# ---------------------------------------------------------------------------
# Instance discovery
# ---------------------------------------------------------------------------

def discover_instances(root: str) -> List[str]:
    instances: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if all(name in filenames for name in ("domain.pddl", "problem.pddl", "gold_plan.txt")):
            instances.append(os.path.relpath(dirpath, root))
    return sorted(instances)


def family_of(rel: str) -> str:
    parts = rel.split(os.sep)
    head = parts[0]
    if head == "experiment_scenarios_3_phases":
        arch = parts[2] if len(parts) > 2 else ""
        arch = arch.replace("_without_semantic", "")
        for name in ("bottleneck", "chain", "mesh", "linear"):
            if arch.startswith(name):
                return name
        return "phases"
    if head == "experiment_cycles_linear":
        if "_cyclic_battery_" in rel:
            return "battery"
        if "_cyclic_loc_" in rel:
            return "location"
        return "cycles_linear"
    if head == "experiment_producer_consumer":
        return "producer_consumer"
    if head == "experiment_graph":
        return "graph_tree"
    return head


def topology_of(rel: str) -> str:
    return rel.split(os.sep)[0]


def heavy_instances(instances: Sequence[str]) -> List[str]:
    result = []
    for rel in instances:
        name = rel.replace(os.sep, "/")
        if (
            re.search(r"experiment_graph/depth_[56]/node_branches_4", name)
            or re.search(r"experiment_cycles_linear/branches_20", name)
            or re.search(r"experiment_scenarios_3_phases/60_actions_in_phase/.+/branches_20", name)
        ):
            result.append(rel)
    return result


def boundary_instances(instances: Sequence[str]) -> List[str]:
    """Two representative instances per family (smallest + longest branches)."""
    buckets: Dict[str, List[str]] = {}
    for rel in instances:
        buckets.setdefault(family_of(rel), []).append(rel)
    result: List[str] = []
    for family in sorted(buckets):
        candidates = sorted(buckets[family])
        result.append(candidates[0])
        if len(candidates) > 1:
            result.append(candidates[-1])
    return result


# ---------------------------------------------------------------------------
# Expander stage
# ---------------------------------------------------------------------------

def _expander_job(job: Tuple[str, str, str]) -> Dict[str, Any]:
    rel, config, output_root = job
    source = os.path.join(DATA_ROOT, rel)
    destination = os.path.join(output_root, rel)
    started = time.time()
    buffer = io.StringIO()
    result: Dict[str, Any] = {
        "instance": rel,
        "config": config,
        "success": False,
        "steps": 0,
        "timeout": False,
        "seconds": 0.0,
        "error": "",
    }
    try:
        with contextlib.redirect_stdout(buffer):
            planned = process_task_folder(
                input_folder=source,
                output_folder=destination,
                targets=CONFIGS[config],
                planner_dir=PLANNER_DIR,
                seed=SEED,
                suffix=config,
                debug=False,
                planner_timeout=PLANNER_TIMEOUT,
            )
        result.update({
            "success": bool(planned.get("success")),
            "steps": int(planned.get("steps", 0)),
            "timeout": bool(planned.get("timeout", False)),
            "fallback_used": bool(planned.get("fallback_used", False)),
            "primary": planned.get("primary"),
        })
        if not planned.get("success"):
            result["error"] = "expander planner produced no plan"
        os.makedirs(os.path.join(destination, config), exist_ok=True)
        with open(
            os.path.join(destination, config, "expander_result.json"),
            "w", encoding="utf-8",
        ) as handle:
            json.dump(result, handle, indent=1)
    except Exception as exc:  # noqa: BLE001 - one bad job must not stop the run
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=5)
    result["seconds"] = round(time.time() - started, 3)
    result["log"] = buffer.getvalue()[-2000:]
    return result


def run_expander(
    jobs: Sequence[Tuple[str, str]],
    output_root: str,
    workers: int,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    payload = [(rel, config, output_root) for rel, config in jobs]
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if workers <= 1:
        iterator: Iterable[Dict[str, Any]] = map(_expander_job, payload)
        for item in iterator:
            results[(item["instance"], item["config"])] = item
            _log(f"[expand {item['config']}] {item['instance']}: "
                 f"{'ok' if item['success'] else 'FAIL'} ({item['steps']} steps, "
                 f"{item['seconds']}s)")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_expander_job, item): item for item in payload}
            for future in as_completed(futures):
                item = future.result()
                results[(item["instance"], item["config"])] = item
                _log(f"[expand {item['config']}] {item['instance']}: "
                     f"{'ok' if item['success'] else 'FAIL'} ({item['steps']} steps, "
                     f"{item['seconds']}s)")
    return results


def load_expander_results(
    jobs: Sequence[Tuple[str, str]],
    output_root: str,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Read ``expander_result.json`` from a previous run (``--reuse``)."""
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rel, config in jobs:
        directory = os.path.join(output_root, rel, config)
        path = os.path.join(directory, "expander_result.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                results[(rel, config)] = json.load(handle)
            continue
        plan_path = os.path.join(directory, "gold_plan.txt")
        results[(rel, config)] = {
            "instance": rel,
            "config": config,
            "success": os.path.exists(plan_path),
            "steps": len(parse_plan_steps(_read(plan_path))) if os.path.exists(plan_path) else 0,
            "timeout": False,
            "seconds": 0.0,
            "error": "" if os.path.exists(plan_path) else "missing artifacts (run without --reuse)",
        }
    return results


# ---------------------------------------------------------------------------
# Semantic stage
# ---------------------------------------------------------------------------

def run_semantic_stage(
    jobs: Sequence[Tuple[str, str]],
    abstract_root: str,
    semantic_root: str,
    pack: Dict[str, Any],
    workers: int,
) -> None:
    """Ground exactly the selected (instance, config) pairs."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def task(job: Tuple[str, str]) -> Dict[str, str]:
        rel, config = job
        return process_instance(
            abstract_root,
            semantic_root,
            os.path.join(rel, config),
            pack,
            verify_planner=True,
            planner_dir=PLANNER_DIR,
            force=True,
        )

    if workers <= 1:
        for job in jobs:
            row = task(job)
            _log(f"[semantic {job[1]}] {job[0]}: {row.get('status')}")
        return

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(task, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            row = future.result()
            _log(f"[semantic {job[1]}] {job[0]}: {row.get('status')}")


# ---------------------------------------------------------------------------
# Per-instance evaluation (P0--P4)
# ---------------------------------------------------------------------------

def evaluate_pair(
    rel: str,
    config: str,
    expander: Dict[str, Any],
    abstract_root: str,
    semantic_root: str,
    pack: Dict[str, Any],
) -> Dict[str, Any]:
    abstract_dir = os.path.join(abstract_root, rel, config)
    semantic_dir = os.path.join(semantic_root, rel, config)
    started = time.time()
    row: Dict[str, Any] = {
        "topology": topology_of(rel),
        "family": family_of(rel),
        "config": config,
        "instance": rel,
        "levels": "",
        "expander_ok": bool(expander.get("success")),
        "expander_steps": expander.get("steps", 0),
        "semantic_ok": False,
        "checks_passed": "0/6",
        "direct_plan_match": False,
        "plan_length_match": False,
        "inverse_plan_match": False,
        "planner_ok": False,
        "planner_steps": "",
        "optimal_match": "",
        "leaks": 0,
        "lint_warnings": 0,
        "seconds": 0.0,
        "error": expander.get("error", ""),
        "p2_issues": [],
        "p3_issues": [],
    }

    report_path = os.path.join(semantic_dir, "report.json")
    if not os.path.exists(report_path):
        row["error"] = row["error"] or "semantic report.json is missing"
        row["seconds"] = round(time.time() - started, 3)
        return row

    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    checks = report.get("checks", {})
    row["semantic_ok"] = report.get("status") == "ok"
    passed = sum(1 for check in checks.values() if check.get("status") == "ok")
    row["checks_passed"] = f"{passed}/{len(checks) or 6}"
    row["lint_warnings"] = len(report.get("warnings", []))
    leaks = checks.get("V4_no_leaks", {}).get("details", {}).get("leaks", [])
    row["leaks"] = len(leaks) if isinstance(leaks, list) else int(bool(leaks))

    details = checks.get("V6_plan", {}).get("details", {})
    planner = details.get("planner", {})
    row["planner_ok"] = bool(planner.get("success"))
    row["planner_steps"] = planner.get("steps", "")

    abstract_plan_text = _read(os.path.join(abstract_dir, "gold_plan.txt"))
    semantic_plan_text = _read(os.path.join(semantic_dir, "gold_plan.txt"))
    abstract_plan = parse_plan_steps(abstract_plan_text)
    semantic_plan = parse_plan_steps(semantic_plan_text)
    row["plan_length_match"] = len(abstract_plan) == len(semantic_plan) and bool(abstract_plan)

    try:
        mapping_path = os.path.join(semantic_dir, "mapping.json")
        from step_generator.validation.semantic_checks import load_mapping

        mapping = load_mapping(mapping_path)
        renamed, _ = rename_plan(abstract_plan_text, mapping)
        inverse = invert_mapping(mapping)
        restored, _ = rename_plan(semantic_plan_text, inverse)
        row["abstract_plan_matches"] = (
            parse_plan_steps(renamed) == semantic_plan
        )
        row["direct_plan_match"] = row["abstract_plan_matches"]
        row["inverse_plan_match"] = (
            parse_plan_steps(restored) == abstract_plan
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"plan comparison failed: {type(exc).__name__}: {exc}"

    try:
        issues = run_semantic_checks(abstract_dir, semantic_dir, pack)
        row["p2_issues"] = [i for i in issues if str(i.get("check", "")).startswith("P2")]
        row["p3_issues"] = [i for i in issues if str(i.get("check", "")).startswith("P3")]
    except Exception as exc:  # noqa: BLE001
        row["p2_issues"] = [{
            "check": "P2/P3",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=5),
        }]

    p0 = bool(row["expander_ok"] and row["semantic_ok"]
              and passed == len(checks))
    if not p0 and not row["error"]:
        failed = [name for name, check in checks.items() if check.get("status") != "ok"]
        row["error"] = "failed checks: " + ", ".join(failed)
    row["seconds"] = round(time.time() - started, 3)
    return row


def _read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


# ---------------------------------------------------------------------------
# Optimality sample (P4.3)
# ---------------------------------------------------------------------------

def _smallest_per_family(rows: Sequence[Dict[str, Any]]) -> List[str]:
    best: Dict[str, Tuple[int, str]] = {}
    for row in rows:
        if row["config"] != "base" or not row["expander_ok"]:
            continue
        family = row["family"]
        steps = int(row["expander_steps"] or 0)
        current = best.get(family)
        if current is None or steps < current[0]:
            best[family] = (steps, row["instance"])
    return [instance for _, instance in best.values()]


def _optimal_run(domain_file: str, problem_file: str, plan_file: str) -> Dict[str, Any]:
    """Optimal solve; CEA fallback for domains with axioms.

    ``seq-opt-lmcut`` (and cost partitioning in general) refuses tasks with
    axioms, which ADL domains produce for ``forall/imply`` preconditions.  A*
    with the admissible ``cea`` heuristic supports them and stays optimal.
    """
    result = run_fast_downward(
        domain_file,
        problem_file,
        plan_file=plan_file,
        mode="seq-opt-lmcut",
        planner_dir=PLANNER_DIR,
        timeout=PLANNER_TIMEOUT,
    )
    if result.get("success"):
        return result
    message = f"{result.get('stdout') or ''}\n{result.get('stderr') or ''}".lower()
    if "does not support axioms" in message or "cost partitioning does not support axioms" in message:
        fallback = run_fast_downward(
            domain_file,
            problem_file,
            plan_file=plan_file,
            mode="astar(cea())",
            planner_dir=PLANNER_DIR,
            timeout=PLANNER_TIMEOUT,
        )
        fallback["fallback_used"] = True
        fallback["fallback_reason"] = "axioms"
        return fallback
    return result


def check_optimal(
    instances: Sequence[str],
    abstract_root: str,
    semantic_root: str,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rel in instances:
        instance_failed = False
        for config in LEVEL_A_CONFIGS:
            abstract_dir = os.path.join(abstract_root, rel, config)
            semantic_dir = os.path.join(semantic_root, rel, config)
            if not os.path.exists(os.path.join(abstract_dir, "domain.pddl")):
                continue
            key = (rel, config)
            if instance_failed:
                results[key] = {
                    "abstract_ok": False,
                    "abstract_steps": 0,
                    "semantic_ok": False,
                    "semantic_steps": None,
                    "match": False,
                    "skipped": True,
                    "seconds": 0.0,
                }
                continue
            started = time.time()
            with tempfile.TemporaryDirectory(prefix="optimal_") as tmp:
                abstract = _optimal_run(
                    os.path.join(abstract_dir, "domain.pddl"),
                    os.path.join(abstract_dir, "problem.pddl"),
                    os.path.join(tmp, "abstract.plan"),
                )
                semantic = None
                if abstract.get("success"):
                    semantic = _optimal_run(
                        os.path.join(semantic_dir, "domain.pddl"),
                        os.path.join(semantic_dir, "problem.pddl"),
                        os.path.join(tmp, "semantic.plan"),
                    )
            item = {
                "abstract_ok": bool(abstract.get("success")),
                "abstract_steps": abstract.get("steps", 0),
                "semantic_ok": bool(semantic and semantic.get("success")),
                "semantic_steps": semantic.get("steps", 0) if semantic else None,
                "match": bool(
                    semantic and semantic.get("success")
                    and semantic.get("steps") == abstract.get("steps")
                ),
                "fallback": bool(
                    abstract.get("fallback_used")
                    or (semantic and semantic.get("fallback_used"))
                ),
                "skipped": False,
                "seconds": round(time.time() - started, 3),
            }
            results[key] = item
            _log(f"[optimal {config}] {rel}: {item}")
            if not item["abstract_ok"]:
                # The optimal planner already cannot close this instance at
                # base; expanded variants are at least as hard.
                instance_failed = True
    return results


# ---------------------------------------------------------------------------
# Determinism (P4.5) and batch/resume checks (P5)
# ---------------------------------------------------------------------------

def _hash_tree(root: str) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            with open(path, "rb") as handle:
                hashes[rel] = hashlib.sha256(handle.read()).hexdigest()
    return hashes


def check_determinism(
    samples: Sequence[Tuple[str, str]],
    abstract_root: str,
    semantic_root: str,
    pack_path: Optional[str],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    for rel, config in samples:
        with tempfile.TemporaryDirectory(prefix="determinism_") as tmp:
            abstract_tmp = os.path.join(tmp, "abstract")
            semantic_tmp = os.path.join(tmp, "semantic")
            _expander_job((rel, config, abstract_tmp))
            files = ("domain.pddl", "problem.pddl", "gold_plan.txt")
            for name in files:
                original = os.path.join(abstract_root, rel, config, name)
                repeated = os.path.join(abstract_tmp, rel, config, name)
                if _read(original) != _read(repeated):
                    issues.append({
                        "check": "P4.5",
                        "instance": rel,
                        "config": config,
                        "message": f"expander is not deterministic for {name}",
                    })
            run_semantics(
                abstract_tmp, semantic_tmp, workers=1,
                verify_planner="none", planner_dir=PLANNER_DIR, force=True,
            )
            for name in files + ("mapping.json",):
                original = os.path.join(semantic_root, rel, config, name)
                repeated = os.path.join(semantic_tmp, rel, config, name)
                if _read(original) != _read(repeated):
                    issues.append({
                        "check": "P4.5",
                        "instance": rel,
                        "config": config,
                        "message": f"semantic mapper is not deterministic for {name}",
                    })
    return issues


def _manifest_ok(root: str) -> Tuple[bool, str]:
    path = os.path.join(root, "manifest.csv")
    if not os.path.exists(path):
        return False, "manifest.csv is missing"
    with open(path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return False, "manifest.csv is empty"
    bad = [row for row in rows if row.get("checks_passed") != "6/6"
           or row.get("status") != "ok"]
    if bad:
        return False, f"{len(bad)} manifest rows are not ok"
    return True, ""


def check_batch(
    samples: Sequence[str],
    config: str,
    abstract_root: str,
    semantic_root: str,
    pack_path: Optional[str],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="batch_") as tmp:
        # ``run`` walks the whole tree, so isolate the sampled instances first.
        subset_root = os.path.join(tmp, "abstract")
        for rel in samples:
            source = os.path.join(abstract_root, rel, config)
            target = os.path.join(subset_root, rel, config)
            os.makedirs(target, exist_ok=True)
            for name in ("domain.pddl", "problem.pddl", "gold_plan.txt"):
                path = os.path.join(source, name)
                if os.path.exists(path):
                    shutil.copy2(path, os.path.join(target, name))

        single = os.path.join(tmp, "single")
        parallel = os.path.join(tmp, "parallel")
        for workers, target in ((1, single), (3, parallel)):
            run_semantics(
                subset_root, target, workers=workers,
                verify_planner="none", planner_dir=PLANNER_DIR, force=True,
            )
        single_hashes = _hash_tree(single)
        parallel_hashes = _hash_tree(parallel)
        for rel in samples:
            prefix = os.path.join(rel, config).replace(os.sep, "/")
            for name, digest in single_hashes.items():
                if not name.replace(os.sep, "/").startswith(prefix + "/"):
                    continue
                if parallel_hashes.get(name) != digest:
                    issues.append({
                        "check": "P5",
                        "instance": rel,
                        "message": f"workers=1 and workers=3 differ for {name}",
                    })

        # resume: a second pass must not rewrite the success artifacts
        before = {
            name: (digest, os.stat(os.path.join(single, name)).st_mtime_ns)
            for name, digest in single_hashes.items()
        }
        run_semantics(
            subset_root, single, workers=1,
            verify_planner="none", planner_dir=PLANNER_DIR, force=False,
        )
        after = _hash_tree(single)
        for name, digest in after.items():
            if name not in before:
                continue
            old_digest, old_mtime = before[name]
            if digest != old_digest:
                issues.append({
                    "check": "P5", "instance": "",
                    "message": f"resume changed {name}",
                })
            new_mtime = os.stat(os.path.join(single, name)).st_mtime_ns
            if new_mtime != old_mtime and name != "manifest.csv":
                issues.append({
                    "check": "P5", "instance": "",
                    "message": f"resume rewrote {name}",
                })

        # force: content must stay identical
        run_semantics(
            subset_root, single, workers=1,
            verify_planner="none", planner_dir=PLANNER_DIR, force=True,
        )
        forced = _hash_tree(single)
        for name, digest in forced.items():
            if name in after and name != "manifest.csv" and digest != after[name]:
                issues.append({
                    "check": "P5", "instance": "",
                    "message": f"--force produced different {name}",
                })

        ok, message = _manifest_ok(single)
        if not ok:
            issues.append({"check": "P5", "instance": "", "message": message})
    return issues


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def _log(message: str) -> None:
    print(message, flush=True)


def write_outputs(
    rows: Sequence[Dict[str, Any]],
    failures: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    output_root: str,
) -> None:
    os.makedirs(output_root, exist_ok=True)
    summary_path = os.path.join(output_root, "summary.csv")
    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["family"], item["instance"], item["config"])):
            record = {key: row.get(key, "") for key in SUMMARY_COLUMNS}
            for key in ("p2_issues", "p3_issues"):
                record[key] = len(record[key]) if isinstance(record[key], list) else 0
            record["levels"] = ",".join(sorted(row.get("levels", [])))
            writer.writerow(record)

    with open(os.path.join(output_root, "failures.json"), "w", encoding="utf-8") as handle:
        json.dump(list(failures), handle, indent=2, ensure_ascii=False)

    with open(os.path.join(output_root, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(render_markdown(rows, failures, meta))


def render_markdown(
    rows: Sequence[Dict[str, Any]],
    failures: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Pipeline validation report\n")
    lines.append(f"Generated: {meta.get('generated', '')}\n")
    lines.append("## Scope\n")
    lines.append(f"- instances: {meta.get('instances', 0)}")
    lines.append(f"- configs: {', '.join(meta.get('configs', []))}")
    lines.append(f"- runs: {len(rows)}")
    lines.append(f"- expander workers: {meta.get('expander_workers')}, "
                 f"semantic workers: {meta.get('semantic_workers')}\n")

    total = len(rows)
    p0_fail = [row for row in rows if not _row_p0(row)]
    plan_fail = [row for row in rows if not row.get("plan_length_match")]
    inverse_fail = [row for row in rows if not row.get("inverse_plan_match")]
    p2_fail = [row for row in rows if row.get("p2_issues")]
    p3_fail = [row for row in rows if row.get("p3_issues")]
    planner_fail = [row for row in rows if not row.get("planner_ok")]
    lines.append("## Acceptance\n")
    lines.append("| check | failures |")
    lines.append("|---|---:|")
    lines.append(f"| P0 pipeline (expander + V1-V6) | {len(p0_fail)} |")
    lines.append(f"| P4 plan length | {len(plan_fail)} |")
    lines.append(f"| P4 inverse plan | {len(inverse_fail)} |")
    lines.append(f"| P2 name semantics | {len(p2_fail)} |")
    lines.append(f"| P3 predicate/type semantics | {len(p3_fail)} |")
    lines.append(f"| P4 independent planner | {len(planner_fail)} |")
    lines.append("")

    optimal = meta.get("optimal", [])
    if optimal:
        matched = sum(1 for item in optimal if item.get("match"))
        unsolved = sum(1 for item in optimal if not item.get("abstract_ok") and not item.get("skipped"))
        fallback = sum(1 for item in optimal if item.get("fallback"))
        lines.append("## Optimal length sample\n")
        lines.append(
            f"- compared: {len(optimal)}, matched: {matched}, "
            f"abstract unsolved: {unsolved}, axiom fallback `astar(cea())`: {fallback}\n"
        )
        lines.append(
            "`seq-opt-lmcut` is used by default; domains that compile ADL "
            "`forall/imply` into axioms (bottleneck/chain phases) are solved "
            "with the admissible `astar(cea())` instead, because cost "
            "partitioning rejects axioms.\n"
        )

    lines.append("## By family\n")
    lines.append("| family | runs | P0 ok | P2 ok | P3 ok | plan ok |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    families = sorted({row["family"] for row in rows})
    for family in families:
        subset = [row for row in rows if row["family"] == family]
        lines.append(
            f"| {family} | {len(subset)} | "
            f"{sum(1 for r in subset if _row_p0(r))} | "
            f"{sum(1 for r in subset if not r.get('p2_issues'))} | "
            f"{sum(1 for r in subset if not r.get('p3_issues'))} | "
            f"{sum(1 for r in subset if r.get('plan_length_match'))} |"
        )
    lines.append("")

    lines.append("## By config\n")
    lines.append("| config | runs | P0 ok | plan ok |")
    lines.append("|---|---:|---:|---:|")
    for config in meta.get("configs", []):
        subset = [row for row in rows if row["config"] == config]
        lines.append(
            f"| {config} | {len(subset)} | "
            f"{sum(1 for r in subset if _row_p0(r))} | "
            f"{sum(1 for r in subset if r.get('plan_length_match'))} |"
        )
    lines.append("")

    lines.append("## Issues\n")
    if not failures:
        lines.append("No failures recorded.\n")
    else:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for failure in failures:
            grouped.setdefault(str(failure.get("check", "other")), []).append(failure)
        for check in sorted(grouped):
            lines.append(f"### {check} ({len(grouped[check])})\n")
            for failure in grouped[check][:30]:
                lines.append(
                    f"- {failure.get('instance', '')} [{failure.get('config', '')}]: "
                    f"{failure.get('message', '')}"
                )
            if len(grouped[check]) > 30:
                lines.append(f"- ... and {len(grouped[check]) - 30} more (see failures.json)")
            lines.append("")

    lines.append("## Checked architectures\n")
    for family in families:
        instances = sorted({row["instance"] for row in rows if row["family"] == family})
        lines.append(f"- **{family}** ({len(instances)}): " + ", ".join(
            f"`{instance}`" for instance in instances[:4]
        ) + (" ..." if len(instances) > 4 else ""))
    lines.append("")
    return "\n".join(lines)


def _row_p0(row: Dict[str, Any]) -> bool:
    return bool(row.get("expander_ok") and row.get("semantic_ok"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_jobs(
    instances: Sequence[str],
    level: str,
) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], Set[str]]]:
    levels: Dict[Tuple[str, str], Set[str]] = {}
    jobs: List[Tuple[str, str]] = []

    def add(rel: str, config: str, tag: str) -> None:
        key = (rel, config)
        if key not in levels:
            levels[key] = set()
            jobs.append(key)
        levels[key].add(tag)

    if level in ("A", "all"):
        for rel in instances:
            for config in LEVEL_A_CONFIGS:
                add(rel, config, "A")
    if level in ("B", "all"):
        for rel in boundary_instances(instances):
            for config in LEVEL_B_CONFIGS:
                add(rel, config, "B")
    if level in ("C", "all"):
        for rel in heavy_instances(instances):
            for config in LEVEL_C_CONFIGS:
                add(rel, config, "C")
    return jobs, levels


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=["A", "B", "C", "all"], default="all")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--semantic-workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N instances (smoke runs)")
    parser.add_argument("--only", default=None, help="substring filter on instance path")
    parser.add_argument("--skip-optimal", action="store_true")
    parser.add_argument("--skip-determinism", action="store_true")
    parser.add_argument("--skip-batch", action="store_true")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse existing abstract/ and semantic/ artifacts")
    parser.add_argument("--output", default=OUTPUT_ROOT)
    parser.add_argument("--pack", default=None)
    args = parser.parse_args(argv)

    pack_path = args.pack
    pack = load_pack(pack_path)

    instances = discover_instances(DATA_ROOT)
    if args.only:
        instances = [rel for rel in instances if args.only.replace("\\", "/") in rel.replace(os.sep, "/")]
    if args.limit:
        # keep at least one representative of each family when limiting
        limited: List[str] = []
        seen: Set[str] = set()
        for rel in instances:
            family = family_of(rel)
            if family in seen:
                continue
            seen.add(family)
            limited.append(rel)
        extra = [rel for rel in instances if rel not in limited]
        instances = (limited + extra)[: args.limit]
    if not instances:
        print("No instances selected", file=sys.stderr)
        return 2

    abstract_root = os.path.join(args.output, "abstract")
    semantic_root = os.path.join(args.output, "semantic")
    os.makedirs(abstract_root, exist_ok=True)
    os.makedirs(semantic_root, exist_ok=True)

    jobs, levels = build_jobs(instances, args.level)
    configs = sorted({config for _, config in jobs})
    _log(f"[plan] {len(instances)} instances, {len(configs)} configs, {len(jobs)} runs")

    started = time.time()
    if args.reuse:
        expander_results = load_expander_results(jobs, abstract_root)
        expander_seconds = 0.0
    else:
        expander_results = run_expander(jobs, abstract_root, workers=args.workers)
        expander_seconds = time.time() - started

        semantic_workers = args.semantic_workers or args.workers
        run_semantic_stage(
            jobs, abstract_root, semantic_root, pack, semantic_workers
        )
    semantic_workers = args.semantic_workers or args.workers

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for rel, config in jobs:
        expander = expander_results.get((rel, config), {
            "success": False, "steps": 0, "error": "expander job did not run",
        })
        row = evaluate_pair(
            rel, config, expander, abstract_root, semantic_root, pack
        )
        row["levels"] = sorted(levels[(rel, config)])
        rows.append(row)
        if not _row_p0(row) or row.get("error"):
            failures.append({
                "check": "P0",
                "instance": rel,
                "config": config,
                "message": row.get("error", "pipeline failed"),
            })
        if not row.get("plan_length_match"):
            failures.append({
                "check": "P4.plan_length",
                "instance": rel,
                "config": config,
                "message": f"abstract {row['expander_steps']} vs semantic plan",
            })
        if not row.get("direct_plan_match"):
            failures.append({
                "check": "P4.direct_plan",
                "instance": rel,
                "config": config,
                "message": "rename_plan(abstract) != semantic gold plan",
            })
        if not row.get("inverse_plan_match"):
            failures.append({
                "check": "P4.inverse_plan",
                "instance": rel,
                "config": config,
                "message": "inverse mapping does not restore the abstract plan",
            })
        for issue in row.get("p2_issues", []):
            failures.append({"check": "P2", "instance": rel, "config": config,
                             "message": issue.get("message", "")})
        for issue in row.get("p3_issues", []):
            failures.append({"check": "P3", "instance": rel, "config": config,
                             "message": issue.get("message", "")})

    optimal_items: List[Dict[str, Any]] = []
    if not args.skip_optimal:
        sample = _smallest_per_family(rows)
        _log(f"[optimal] sample: {sample}")
        optimal = check_optimal(sample, abstract_root, semantic_root)
        by_pair = {(row["instance"], row["config"]): row for row in rows}
        for (rel, config), item in optimal.items():
            optimal_items.append({"instance": rel, "config": config, **item})
            row = by_pair.get((rel, config))
            if row is not None:
                row["optimal_match"] = item["match"]
                if item["abstract_ok"] and not item["match"]:
                    failures.append({
                        "check": "P4.optimal",
                        "instance": rel,
                        "config": config,
                        "message": (
                            f"optimal lengths differ: abstract {item['abstract_steps']}, "
                            f"semantic {item['semantic_steps']}"
                        ),
                    })

    if not args.skip_determinism:
        sample = [(row["instance"], row["config"]) for row in rows
                  if row["config"] in ("acts_5", "combo_max")][:6]
        _log(f"[determinism] sample: {sample}")
        for issue in check_determinism(sample, abstract_root, semantic_root, pack_path):
            failures.append(issue)

    if not args.skip_batch:
        sample = [row["instance"] for row in rows if row["config"] == "base"][:3]
        if sample:
            _log(f"[batch] sample: {sample}")
            for issue in check_batch(
                sample, "base", abstract_root, semantic_root, pack_path
            ):
                failures.append(issue)

    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "instances": len(instances),
        "configs": configs,
        "expander_workers": args.workers,
        "semantic_workers": semantic_workers,
        "expander_seconds": round(expander_seconds, 2),
        "total_seconds": round(time.time() - started, 2),
        "optimal": optimal_items,
        "pack_version": pack.get("version"),
    }
    write_outputs(rows, failures, meta, args.output)

    p0_failures = sum(1 for row in rows if not _row_p0(row))
    _log(f"[done] {len(rows)} runs, P0 failures: {p0_failures}, "
         f"recorded issues: {len(failures)}, {meta['total_seconds']}s")
    _log(f"[done] report: {os.path.join(args.output, 'summary.md')}")
    return 0 if p0_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

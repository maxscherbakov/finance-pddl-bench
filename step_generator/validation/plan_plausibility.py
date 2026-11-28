#!/usr/bin/env python3
"""Check that the semantic plans read like a plausible business process.

``semantic_validate`` proves that the mapping is a rename-only bijection and
``validation/semantic_checks.py`` checks that the names keep their attributes.
This module adds the ordering question the user actually cares about: does the
*executed* plan ever go backwards, e.g. "disbursement" before "underwriting",
or "close the case" before "open the case"?

The source datasets encode the intended order explicitly through the object
families (``phase_N_branch_N_task_M``, ``worker_N_step_M``, ``main_step_M``)
and the ``next_task`` edges.  Because plans are DAG traversals, raw token
order is not meaningful (a node is repeated as the ``from`` side of several
edges), so the check is **edge based**: for every adjacent pair of task
arguments of a plan step, the target must not move to an earlier stage, and
inside one chain it must not move to an earlier step.  A reset to step 0
(``open_case``) is the only allowed decrease.  Cross-chain edges (graph
fan-out) are only checked for stage monotonicity.

Additional checks per instance:

* no leaked ``unknown_*`` names in any mapping category;
* semantic plan length equals the abstract plan length.

Usage
-----
    python3 validation/plan_plausibility.py --root output/benchmark
    python3 validation/plan_plausibility.py --root /tmp/opencode/probe_out \\
        --only planbench_data_suboptimal --workers 8

Results are written to ``output/plausibility`` (override with ``--output``):
``checks.csv``, ``summary.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from step_generator.semantic_mapper import DEFAULT_PACK_PATH, load_pack  # noqa: E402
from step_generator.semantic_validate import count_plan_steps  # noqa: E402
from step_generator.validation.semantic_checks import parse_plan, read  # noqa: E402

DEFAULT_ROOT = os.path.join(REPO_ROOT, "output", "benchmark")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "output", "plausibility")

CSV_FIELDS = [
    "instance",
    "status",
    "abstract_steps",
    "semantic_steps",
    "length_ok",
    "edges",
    "stage_violations",
    "step_violations",
    "cross_chain_edges",
    "unknown_names",
    "fallbacks",
    "issues",
]


# ---------------------------------------------------------------------------
# Source-family parsing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceTask:
    kind: str
    chain: Tuple[Any, ...]
    stage: int
    step: int


def _token_step(token: str, step_pattern: str) -> Optional[int]:
    match = re.match(step_pattern, token)
    if not match:
        return None
    return int(match.group(1))


def _stage_number(pack: Dict[str, Any], stage: str) -> int:
    names = list(pack.get("stage_names") or [])
    if stage in names:
        return names.index(stage) + 1
    return 1


def parse_source_task(name: str, pack: Dict[str, Any]) -> Optional[SourceTask]:
    """Map a source symbol like ``phase_1_branch_2_task_3`` to its order."""
    patterns = pack["source_patterns"]
    step_pattern = patterns["step_token"]

    match = re.match(patterns["phase_branch_task"], name)
    if match:
        token = match.group(3)
        if token == "start":
            step = 0
        elif token == "end":
            step = 10 ** 6
        else:
            step = int(token)
        return SourceTask(
            kind="branch",
            chain=("branch", int(match.group(2))),
            stage=int(match.group(1)),
            step=step,
        )

    match = re.match(patterns["department_stage_token"], name)
    if match:
        stage = pack.get("stage_aliases", {}).get(match.group(2), match.group(2))
        token = match.group(3)
        if token == "start":
            step = 0
        elif token == "end":
            step = 10 ** 6
        else:
            parsed = _token_step(token, step_pattern)
            if parsed is None:
                return None
            step = parsed
        stage_number = _stage_number(pack, stage)
        return SourceTask(
            kind="department",
            chain=("department", match.group(1), stage_number),
            stage=stage_number,
            step=step,
        )

    match = re.match(patterns["worker_step"], name)
    if match:
        return SourceTask(
            kind="worker",
            chain=("worker", int(match.group(1))),
            stage=1,
            step=int(match.group(2)),
        )

    match = re.match(patterns["main_step"], name)
    if match:
        return SourceTask(
            kind="main",
            chain=("main",),
            stage=1,
            step=int(match.group(1)),
        )

    return None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_semantic_dirs(root: str, only: Optional[Sequence[str]] = None) -> List[str]:
    found: List[str] = []
    for directory, _, files in os.walk(root):
        if "mapping.json" not in files:
            continue
        relative = os.path.relpath(directory, root)
        if only and not any(selector in relative for selector in only):
            continue
        found.append(directory)
    return sorted(found)


def paired_abstract_dir(semantic_dir: str) -> Optional[str]:
    """Return the sibling ``abstract`` folder of a ``semantic`` folder."""
    parts = os.path.normpath(semantic_dir).split(os.sep)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "semantic":
            candidate = os.sep.join(parts[:index] + ["abstract"] + parts[index + 1:])
            if os.path.isdir(candidate):
                return candidate
            return None
    return None


def find_abstract_plan(abstract_dir: str) -> Optional[str]:
    """Locate ``gold_plan.txt`` under an abstract folder.

    The builder writes ``abstract/<...>/{domain,problem,gold_plan}`` while the
    validation harness nests one ``out`` level deeper, so accept both.
    """
    direct = os.path.join(abstract_dir, "gold_plan.txt")
    if os.path.isfile(direct):
        return direct
    found: List[str] = []
    for directory, _, files in os.walk(abstract_dir):
        if "gold_plan.txt" in files:
            found.append(os.path.join(directory, "gold_plan.txt"))
    return found[0] if len(found) == 1 else None


# ---------------------------------------------------------------------------
# Per-instance check
# ---------------------------------------------------------------------------

def _invert(mapping: Dict[str, Any]) -> Dict[str, str]:
    inverse: Dict[str, str] = {}
    for category in ("objects", "constants"):
        for source, target in (mapping.get(category) or {}).items():
            inverse.setdefault(str(target), source)
    return inverse


def _unknown_names(mapping: Dict[str, Any]) -> List[str]:
    unknown: List[str] = []
    for category in (
        "domain", "problem", "types", "predicates", "actions",
        "constants", "objects", "variables",
    ):
        for value in (mapping.get(category) or {}).values():
            text = str(value)
            if text.startswith("unknown_"):
                unknown.append(text)
    return unknown


def _plan_edges(
    semantic_plan: str,
    inverse: Dict[str, str],
    pack: Dict[str, Any],
) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
    """Return (edges, stage_violations, step_violations, cross_chain, samples)."""
    edges = stage_violations = step_violations = cross_chain = 0
    samples: List[Dict[str, Any]] = []
    for line in parse_plan(semantic_plan):
        sources: List[str] = []
        for token in line[1:]:
            source = inverse.get(token)
            if source is not None:
                sources.append(source)
        tasks = [task for task in (parse_source_task(s, pack) for s in sources) if task]
        for before, after in zip(tasks, tasks[1:]):
            edges += 1
            same_chain = before.chain == after.chain
            if not same_chain:
                cross_chain += 1
            if after.stage < before.stage:
                stage_violations += 1
                if len(samples) < 5:
                    samples.append({
                        "kind": "stage",
                        "from": before.kind + str(before.chain),
                        "to": after.kind + str(after.chain),
                    })
                continue
            if same_chain and after.stage == before.stage and after.step < before.step:
                if after.step == 0:
                    continue
                step_violations += 1
                if len(samples) < 5:
                    samples.append({
                        "kind": "step",
                        "from": f"{before.kind}{before.chain}@{before.step}",
                        "to": f"{after.kind}{after.chain}@{after.step}",
                    })
    return edges, stage_violations, step_violations, cross_chain, samples


def check_instance(semantic_dir: str, root: str, pack: Dict[str, Any]) -> Dict[str, Any]:
    instance = os.path.relpath(semantic_dir, root)
    mapping_path = os.path.join(semantic_dir, "mapping.json")
    try:
        with open(mapping_path, "r", encoding="utf-8") as handle:
            mapping = json.load(handle)
    except (OSError, ValueError) as exc:
        return {
            "instance": instance,
            "status": "failed",
            "issues": f"mapping.json: {type(exc).__name__}: {exc}",
        }

    semantic_plan_path = os.path.join(semantic_dir, "gold_plan.txt")
    semantic_plan = read(semantic_plan_path)
    semantic_steps = count_plan_steps(semantic_plan)

    issues: List[str] = []
    if not semantic_plan:
        issues.append("semantic gold_plan.txt is missing")

    unknown = _unknown_names(mapping)
    if unknown:
        issues.append(f"unknown names: {len(unknown)}")

    inverse = _invert(mapping)
    edges, stage_bad, step_bad, cross_chain, samples = _plan_edges(
        semantic_plan, inverse, pack
    )
    if stage_bad:
        issues.append(f"stage order violations: {stage_bad}")
    if step_bad:
        issues.append(f"step order violations: {step_bad}")

    abstract_dir = paired_abstract_dir(semantic_dir)
    abstract_steps: Any = ""
    length_ok: Any = ""
    if abstract_dir:
        abstract_plan_path = find_abstract_plan(abstract_dir)
        if abstract_plan_path:
            abstract_steps = count_plan_steps(read(abstract_plan_path))
            length_ok = abstract_steps == semantic_steps
            if not length_ok:
                issues.append(
                    f"plan length changed: abstract={abstract_steps} semantic={semantic_steps}"
                )

    fallbacks = len(mapping.get("fallbacks") or [])
    failed = bool(
        not semantic_plan
        or unknown
        or stage_bad
        or step_bad
        or length_ok is False
    )
    return {
        "instance": instance,
        "status": "failed" if failed else "ok",
        "abstract_steps": abstract_steps,
        "semantic_steps": semantic_steps,
        "length_ok": length_ok,
        "edges": edges,
        "stage_violations": stage_bad,
        "step_violations": step_bad,
        "cross_chain_edges": cross_chain,
        "unknown_names": len(unknown),
        "fallbacks": fallbacks,
        "issues": "; ".join(issues),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------

def _topology(instance: str) -> str:
    return instance.split(os.sep)[0]


def summarize(records: Sequence[Dict[str, Any]], root: str) -> Dict[str, Any]:
    totals = {
        "instances": len(records),
        "ok": sum(1 for record in records if record.get("status") == "ok"),
        "failed": sum(1 for record in records if record.get("status") != "ok"),
        "edges": sum(int(record.get("edges") or 0) for record in records),
        "stage_violations": sum(
            int(record.get("stage_violations") or 0) for record in records
        ),
        "step_violations": sum(
            int(record.get("step_violations") or 0) for record in records
        ),
        "cross_chain_edges": sum(
            int(record.get("cross_chain_edges") or 0) for record in records
        ),
        "unknown_names": sum(
            int(record.get("unknown_names") or 0) for record in records
        ),
        "fallbacks": sum(int(record.get("fallbacks") or 0) for record in records),
        "length_checked": sum(
            1 for record in records if record.get("length_ok") != ""
        ),
        "length_mismatches": sum(
            1 for record in records if record.get("length_ok") is False
        ),
    }
    by_topology: Dict[str, Dict[str, int]] = {}
    for record in records:
        key = _topology(record["instance"])
        bucket = by_topology.setdefault(key, {"instances": 0, "failed": 0})
        bucket["instances"] += 1
        if record.get("status") != "ok":
            bucket["failed"] += 1
    return {"root": os.path.abspath(root), "totals": totals, "by_topology": by_topology}


def write_reports(
    records: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
    output_dir: str,
) -> Tuple[str, str, str]:
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "checks.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in sorted(records, key=lambda item: item["instance"]):
            writer.writerow({field: record.get(field, "") for field in CSV_FIELDS})

    json_path = os.path.join(output_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"summary": summary, "failures": [
                record for record in records if record.get("status") != "ok"
            ]},
            handle,
            ensure_ascii=False,
            indent=2,
        )
        handle.write("\n")

    totals = summary["totals"]
    lines = [
        "# Plan plausibility",
        "",
        f"Root: `{summary['root']}`",
        "",
        "| metric | value |",
        "|---|---|",
        f"| instances | {totals['instances']} |",
        f"| ok | {totals['ok']} |",
        f"| failed | {totals['failed']} |",
        f"| plan edges checked | {totals['edges']} |",
        f"| stage-order violations | {totals['stage_violations']} |",
        f"| step-order violations | {totals['step_violations']} |",
        f"| cross-chain edges | {totals['cross_chain_edges']} |",
        f"| unknown names | {totals['unknown_names']} |",
        f"| fallbacks | {totals['fallbacks']} |",
        f"| plan length checked | {totals['length_checked']} |",
        f"| plan length mismatches | {totals['length_mismatches']} |",
        "",
    ]
    failing = [record for record in records if record.get("status") != "ok"]
    if failing:
        lines.append("## Failures")
        lines.append("")
        lines.append("| instance | issues |")
        lines.append("|---|---|")
        for record in failing[:50]:
            lines.append(f"| `{record['instance']}` | {record.get('issues', '')} |")
        if len(failing) > 50:
            lines.append(f"| ... | {len(failing) - 50} more |")
        lines.append("")
    md_path = os.path.join(output_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return csv_path, json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_all(instances: Sequence[str], root: str, pack: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [check_instance(directory, root, pack) for directory in instances]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=DEFAULT_ROOT, help="tree with semantic/*/mapping.json")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--pack", default=DEFAULT_PACK_PATH)
    parser.add_argument("--only", action="append", default=None, help="substring filter (repeatable)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    pack = load_pack(args.pack)
    instances = discover_semantic_dirs(args.root, args.only)
    if args.limit:
        instances = instances[: args.limit]
    if not instances:
        print(f"[plausibility] no semantic folders under {args.root!r}", file=sys.stderr)
        return 2

    print(
        f"[plausibility] root={args.root} instances={len(instances)} "
        f"workers={args.workers}",
        flush=True,
    )
    if args.workers <= 1:
        records = []
        for index, directory in enumerate(instances, 1):
            record = check_instance(directory, args.root, pack)
            records.append(record)
            if args.progress_every and (
                index % args.progress_every == 0 or index == len(instances)
            ):
                print(f"[plausibility {index}/{len(instances)}]", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(
                _worker,
                [(directory, args.root, args.pack) for directory in instances],
            ))

    summary = summarize(records, args.root)
    csv_path, json_path, md_path = write_reports(records, summary, args.output)
    totals = summary["totals"]
    print(
        f"[plausibility] ok={totals['ok']} failed={totals['failed']} "
        f"edges={totals['edges']} stage={totals['stage_violations']} "
        f"step={totals['step_violations']} unknown={totals['unknown_names']} "
        f"length_mismatch={totals['length_mismatches']}"
    )
    print(f"[plausibility] wrote {csv_path}")
    print(f"[plausibility] wrote {json_path}")
    print(f"[plausibility] wrote {md_path}")
    return 1 if totals["failed"] else 0


def _worker(args: Tuple[str, str, str]) -> Dict[str, Any]:
    directory, root, pack_path = args
    return check_instance(directory, root, load_pack(pack_path))


if __name__ == "__main__":
    raise SystemExit(main())

"""Shuffle PDDL presentation order without changing the planning task.

The upstream ``planbench_data_shuffled`` datasets only permute the ``:objects``
and ``:init`` sections of ``problem.pddl`` (the domains and the gold plans are
byte-identical to the base datasets).  Our expander rebuilds the AST
canonically, so a shuffle applied *before* expansion is lost.  The robust
order is therefore ``base -> expander -> shuffler``: take the already expanded
abstract instance and permute it here.

What is shuffled (all semantically neutral in PDDL):

* ``:objects`` -- object declarations (name/type pairs) are re-emitted in a
  random order, one pair per entry, so the graph can no longer be read off the
  declaration order;
* ``:init`` -- initial facts (``next_task`` edges, ``task_completed`` flags,
  ``transition_mode`` facts, unary properties) are permuted;
* optionally the domain (``--domain``): ``:predicates`` declarations and
  ``:action`` blocks are permuted.

``:types``, ``:constants``, ``:goal``, requirements and the gold plan are left
untouched.  Every shuffled instance is checked to keep the same typed objects,
the same multiset of init facts, the same goal and the same domain symbols;
with ``--check-mapping`` (default) the semantic mapping built from the shuffled
instance must be identical to the mapping of the original one.

Usage::

    python3 shuffler.py --input output/benchmark/abstract \\
        --output output/benchmark_shuffled/abstract --workers 4

    python3 benchmark_builder.py --skip-expand --output-root output/benchmark_shuffled  # later
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pddl_parser import parse_pddl, unparse_pddl  # noqa: E402

DEFAULT_PACK_PATH = os.path.join(REPO_ROOT, "packs", "finance_banking_v1.json")
MANIFEST_FIELDS = [
    "source",
    "target",
    "status",
    "objects",
    "init_facts",
    "predicates",
    "actions",
    "mapping_stable",
    "error",
]


# ===========================================================================
# AST helpers
# ===========================================================================

def _section_index(ast: List[Any], key: str) -> Optional[int]:
    for index, node in enumerate(ast):
        if isinstance(node, list) and node and node[0] == key:
            return index
    return None


def _section(ast: List[Any], key: str) -> Optional[List[Any]]:
    index = _section_index(ast, key)
    return ast[index] if index is not None else None


def _split_typed_objects(entries: Sequence[Any]) -> List[Tuple[str, str]]:
    """Robust flattening of ``:objects`` / ``:constants`` typed lists."""
    pairs: List[Tuple[str, str]] = []
    pending: List[str] = []
    current = "object"
    index = 0
    while index < len(entries):
        token = entries[index]
        if isinstance(token, list):
            pairs.extend((name, current) for name in token)
            index += 1
            continue
        if token == "-":
            current = entries[index + 1]
            pairs.extend((name, current) for name in pending)
            pending = []
            index += 2
            continue
        pending.append(token)
        index += 1
    pairs.extend((name, current) for name in pending)
    return pairs


def _shuffle_objects(section: List[Any], rng: random.Random) -> List[Any]:
    """Permute typed object declarations, one ``name - type`` pair each."""
    pairs = _split_typed_objects(section[1:])
    rng.shuffle(pairs)
    shuffled: List[Any] = [section[0]]
    for name, type_name in pairs:
        if type_name == "object":
            shuffled.append(name)
        else:
            shuffled.extend([name, "-", type_name])
    return shuffled


def _shuffle_facts(section: List[Any], rng: random.Random) -> List[Any]:
    """Permute ``:init`` entries, keeping each fact intact."""
    facts = list(section[1:])
    rng.shuffle(facts)
    return [section[0]] + facts


def _shuffle_domain(ast: List[Any], rng: random.Random) -> Tuple[List[Any], int, int]:
    """Permute ``:predicates`` declarations and ``:action`` blocks."""
    predicates = _section(ast, ":predicates")
    predicate_count = 0
    if predicates is not None and len(predicates) > 1:
        declarations = list(predicates[1:])
        rng.shuffle(declarations)
        predicates[:] = [predicates[0]] + declarations
        predicate_count = len(declarations)

    action_indexes = [
        index for index, node in enumerate(ast)
        if isinstance(node, list) and node and node[0] == ":action"
    ]
    actions = [ast[index] for index in action_indexes]
    rng.shuffle(actions)
    for index, action in zip(action_indexes, actions):
        ast[index] = action
    return ast, predicate_count, len(actions)


# ===========================================================================
# Structure comparison (invariance proof)
# ===========================================================================

def _canon_fact(fact: Any) -> str:
    if isinstance(fact, list):
        return "(" + " ".join(_canon_fact(item) for item in fact) + ")"
    return str(fact)


def _canon_goal(goal: Any) -> str:
    """Canonical form ignoring conjunction order."""
    if isinstance(goal, list):
        head = goal[0] if goal else ""
        if head in ("and", "or") and len(goal) > 1:
            children = sorted(_canon_goal(item) for item in goal[1:])
            return f"({head} {' '.join(children)})"
        return "(" + " ".join(_canon_goal(item) for item in goal) + ")"
    return str(goal)


def structure_signature(domain_ast: List[Any], problem_ast: List[Any]) -> Dict[str, Any]:
    """Everything that must survive a presentation-order shuffle."""
    problem_objects = _section(problem_ast, ":objects")
    problem_init = _section(problem_ast, ":init")
    problem_goal = _section(problem_ast, ":goal")
    domain_predicates = _section(domain_ast, ":predicates")
    return {
        "objects": sorted(_split_typed_objects(problem_objects[1:]))
        if problem_objects else [],
        "init": sorted(_canon_fact(fact) for fact in (problem_init[1:] if problem_init else [])),
        "goal": _canon_goal(problem_goal[1] if problem_goal and len(problem_goal) > 1 else []),
        "predicates": sorted(
            _canon_fact(item) for item in (domain_predicates[1:] if domain_predicates else [])
        ),
        "actions": sorted(
            str(node[1]) for node in domain_ast
            if isinstance(node, list) and node and node[0] == ":action"
        ),
    }


# ===========================================================================
# Single instance
# ===========================================================================

def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)


def shuffle_instance(
    source_dir: str,
    target_dir: str,
    *,
    seed: int = 42,
    shuffle_domain: bool = False,
    check_mapping: bool = False,
    pack_path: Optional[str] = DEFAULT_PACK_PATH,
    force: bool = False,
    instance_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Shuffle one expanded instance (``domain.pddl`` + ``problem.pddl``).

    ``instance_key`` is the stable identifier mixed into the RNG seed (the
    source-relative path in tree runs).  Without it the directory basename is
    used, so two instances that happen to share a leaf name get the same
    permutation.

    Returns a record with the counts and, if requested, a ``mapping_stable``
    flag proving that the semantic naming is independent of the new order.
    """
    record: Dict[str, Any] = {
        "source": source_dir,
        "target": target_dir,
        "status": "failed",
        "objects": 0,
        "init_facts": 0,
        "predicates": 0,
        "actions": 0,
        "error": "",
        "mapping_stable": "",
    }
    domain_path = os.path.join(source_dir, "domain.pddl")
    problem_path = os.path.join(source_dir, "problem.pddl")
    if not os.path.isfile(domain_path) or not os.path.isfile(problem_path):
        record["error"] = "missing domain.pddl/problem.pddl"
        return record

    if not force and os.path.isfile(os.path.join(target_dir, "problem.pddl")):
        record["status"] = "cached"
        return record

    key = instance_key or os.path.basename(os.path.normpath(source_dir))
    rng_problem = random.Random(f"{seed}:problem:{key}")
    rng_domain = random.Random(f"{seed}:domain:{key}")
    domain_ast = parse_pddl(_read(domain_path))
    problem_ast = parse_pddl(_read(problem_path))
    original = structure_signature(domain_ast, problem_ast)

    shuffled_domain = copy.deepcopy(domain_ast)
    if shuffle_domain:
        shuffled_domain, predicate_count, action_count = _shuffle_domain(
            shuffled_domain, rng_domain
        )
    else:
        predicate_count = len(_section(shuffled_domain, ":predicates")[1:]) \
            if _section(shuffled_domain, ":predicates") else 0
        action_count = sum(
            1 for node in shuffled_domain
            if isinstance(node, list) and node and node[0] == ":action"
        )

    shuffled_problem = copy.deepcopy(problem_ast)
    objects_index = _section_index(shuffled_problem, ":objects")
    if objects_index is not None:
        shuffled_problem[objects_index] = _shuffle_objects(
            shuffled_problem[objects_index], rng_problem
        )
    init_index = _section_index(shuffled_problem, ":init")
    if init_index is not None:
        shuffled_problem[init_index] = _shuffle_facts(
            shuffled_problem[init_index], rng_problem
        )

    shuffled_signature = structure_signature(shuffled_domain, shuffled_problem)
    if shuffled_signature != original:
        changed = [key for key in original if original[key] != shuffled_signature.get(key)]
        record["error"] = f"structure changed: {', '.join(changed)}"
        return record

    if check_mapping:
        from semantic_mapper import build_mapping, extract_profile, load_pack

        pack = load_pack(pack_path)
        before = build_mapping(extract_profile(domain_ast, problem_ast), pack).to_dict()
        after = build_mapping(extract_profile(shuffled_domain, shuffled_problem), pack).to_dict()
        for category in (
            "domain", "problem", "types", "predicates", "actions",
            "constants", "objects", "variables",
        ):
            if before.get(category) != after.get(category):
                record["error"] = f"semantic mapping changed: {category}"
                return record
        record["mapping_stable"] = True

    os.makedirs(target_dir, exist_ok=True)
    # Keep every non-PDDL artefact (gold plan, expander metadata) untouched.
    for name in os.listdir(source_dir):
        source_path = os.path.join(source_dir, name)
        target_path = os.path.join(target_dir, name)
        if not os.path.isfile(source_path):
            continue
        if name in ("domain.pddl", "problem.pddl"):
            continue
        shutil.copy2(source_path, target_path)

    _write(os.path.join(target_dir, "domain.pddl"), unparse_pddl(shuffled_domain))
    _write(os.path.join(target_dir, "problem.pddl"), unparse_pddl(shuffled_problem))

    record.update(
        {
            "status": "ok",
            "objects": len(original["objects"]),
            "init_facts": len(original["init"]),
            "predicates": predicate_count,
            "actions": action_count,
        }
    )
    return record


# ===========================================================================
# Tree runner
# ===========================================================================

def discover_instances(root: str) -> List[str]:
    instances: List[str] = []
    for directory, _, files in os.walk(root):
        if "domain.pddl" in files and "problem.pddl" in files:
            instances.append(directory)
    return sorted(instances)


def _matches(rel_path: str, only: Optional[Iterable[str]]) -> bool:
    if not only:
        return True
    for selector in only:
        selector = str(selector)
        if selector.endswith("*"):
            if rel_path.startswith(selector[:-1]):
                return True
        elif rel_path == selector or rel_path.startswith(selector + os.sep):
            return True
    return False


def _shuffle_worker(
    source_dir: str,
    target_dir: str,
    instance_key: str,
    seed: int,
    shuffle_domain: bool,
    check_mapping: bool,
    pack_path: Optional[str],
    force: bool,
) -> Dict[str, Any]:
    """Picklable wrapper for ``ProcessPoolExecutor``."""
    return shuffle_instance(
        source_dir,
        target_dir,
        seed=seed,
        shuffle_domain=shuffle_domain,
        check_mapping=check_mapping,
        pack_path=pack_path,
        force=force,
        instance_key=instance_key,
    )


def shuffle_tree(
    *,
    source_root: str,
    target_root: str,
    seed: int = 42,
    shuffle_domain: bool = False,
    check_mapping: bool = True,
    pack_path: Optional[str] = DEFAULT_PACK_PATH,
    only: Optional[Iterable[str]] = None,
    force: bool = False,
    workers: int = 1,
    progress_every: int = 25,
) -> Dict[str, Any]:
    """Shuffle every instance under ``source_root`` into ``target_root``."""
    source_root = os.path.abspath(source_root)
    target_root = os.path.abspath(target_root)
    instances = [
        path for path in discover_instances(source_root)
        if _matches(os.path.relpath(path, source_root), only)
    ]
    if not instances:
        raise ValueError(f"no PDDL instances under {source_root!r}")

    tasks = [
        (
            path,
            os.path.join(target_root, os.path.relpath(path, source_root)),
            os.path.relpath(path, source_root),
        )
        for path in instances
    ]
    print(
        f"[shuffle] instances={len(tasks)} seed={seed} "
        f"domain={'yes' if shuffle_domain else 'no'} workers={workers}"
    )

    def work(task: Tuple[str, str, str]) -> Dict[str, Any]:
        return shuffle_instance(
            task[0],
            task[1],
            seed=seed,
            shuffle_domain=shuffle_domain,
            check_mapping=check_mapping,
            pack_path=pack_path,
            force=force,
            instance_key=task[2],
        )

    records: List[Dict[str, Any]] = []
    if workers <= 1:
        for index, task in enumerate(tasks, 1):
            record = work(task)
            records.append(record)
            if progress_every and (index % progress_every == 0 or index == len(tasks)):
                print(f"[shuffle {index}/{len(tasks)}] {record['status']}")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing

        try:
            context = multiprocessing.get_context("fork")
        except (ImportError, ValueError):  # pragma: no cover - non-POSIX
            context = None
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            futures = {
                pool.submit(
                    _shuffle_worker,
                    task[0],
                    task[1],
                    task[2],
                    seed,
                    shuffle_domain,
                    check_mapping,
                    pack_path,
                    force,
                ): task
                for task in tasks
            }
            for index, future in enumerate(as_completed(futures), 1):
                records.append(future.result())
                if progress_every and (index % progress_every == 0 or index == len(tasks)):
                    print(f"[shuffle {index}/{len(tasks)}] done")

    counts: Dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    failures = [record for record in records if record["status"] == "failed"]

    summary = {
        "source_root": source_root,
        "target_root": target_root,
        "seed": seed,
        "shuffle_domain": shuffle_domain,
        "check_mapping": check_mapping,
        "instances": len(tasks),
        "status_counts": counts,
        "mapping_unstable": sum(
            1 for record in records if record.get("mapping_stable") is False
        ),
        "failures": failures,
    }

    manifest_path = os.path.join(target_root, "shuffle_manifest.csv")
    os.makedirs(target_root, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in sorted(records, key=lambda item: item["target"]):
            row = {field: record.get(field, "") for field in MANIFEST_FIELDS}
            row["source"] = os.path.relpath(record["source"], source_root)
            row["target"] = os.path.relpath(record["target"], target_root)
            writer.writerow(row)
    with open(os.path.join(target_root, "shuffle_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"[shuffle] status: {counts}")
    if failures:
        print(f"[shuffle] failures: {len(failures)}", file=sys.stderr)
        for failure in failures[:10]:
            print(
                f"  {os.path.relpath(failure['source'], source_root)}: "
                f"{failure['error']}",
                file=sys.stderr,
            )
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shuffle :objects/:init (and optionally the domain) of expanded PDDL instances"
    )
    parser.add_argument("--input", required=True, help="root with expanded domain.pddl/problem.pddl")
    parser.add_argument("--output", required=True, help="target root for the shuffled tree")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain", action="store_true", help="also shuffle :predicates and :action blocks")
    parser.add_argument("--only", action="append", default=None, help="relative path/prefix (may repeat)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="overwrite existing shuffled instances")
    parser.add_argument("--pack", default=DEFAULT_PACK_PATH)
    parser.add_argument(
        "--no-check-mapping",
        action="store_true",
        help="skip the semantic-mapping invariance check",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        print("[CONFIG] --workers must be >= 1", file=sys.stderr)
        return 2
    try:
        summary = shuffle_tree(
            source_root=args.input,
            target_root=args.output,
            seed=args.seed,
            shuffle_domain=args.domain,
            check_mapping=not args.no_check_mapping,
            pack_path=args.pack,
            only=args.only,
            force=args.force,
            workers=args.workers,
            progress_every=args.progress_every,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[CONFIG] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

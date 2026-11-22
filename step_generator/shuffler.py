"""Shuffle PDDL presentation order without changing the planning task.

The upstream ``planbench_data_shuffled`` datasets only permute the ``:objects``
and ``:init`` sections of ``problem.pddl`` (the domains and the gold plans are
byte-identical to the base datasets).  Our expander rebuilds the AST
canonically, so a shuffle applied *before* expansion is lost.  The robust
order is therefore ``base -> expander -> shuffler``: take the already expanded
abstract instance and permute it here.

What is shuffled (all semantically neutral in PDDL):

* ``:objects`` -- object declarations are shuffled, then grouped per type as
  ``obj_a obj_b ... - type``, so the graph can no longer be read off the
  declaration order and same-type objects share one line;
* ``:init`` -- initial facts (``next_task`` edges, ``task_completed`` flags,
  ``transition_mode`` facts, unary properties) are permuted;
* optionally the domain (``--domain``): ``:predicates`` declarations and
  ``:action`` blocks are permuted.

``:types``, ``:constants``, ``:goal``, requirements and the gold plan are left
untouched.  Every shuffled instance is checked to keep the same typed objects,
the same multiset of init facts, the same goal and the same domain symbols;
with ``--check-mapping`` (default) the semantic mapping built from the shuffled
instance must be identical to the mapping of the original one.

Seeded permutations are a pure function of ``(seed, instance_key)``: the
sections are canonically sorted before ``rng.shuffle``, so the result does not
depend on the current presentation order and re-applying the same seed is
idempotent.  Each result directory gets a ``shuffle.json`` marker recording the
seed, instance key and post-shuffle hashes; ``shuffle_instance`` uses it to
serve only a genuinely matching cache.

:func:`shuffle_in_place` applies the same permutation to an instance in its
build location.  ``benchmark_builder`` uses it as a post-expansion phase for
the versions with ``shuffle=True`` (``shuffled``, ``suboptimal``,
``suboptimal_config_3_2_3_4``), which is what mixes the ``transition_mode`` and
``ext_pred_*`` facts appended by the expander into the rest of ``:init``.

Usage::

    python3 shuffler.py --input output/benchmark/abstract \\
        --output output/benchmark_shuffled/abstract --workers 4

    python3 benchmark_builder.py --variants suboptimal --workers 4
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pddl_parser import parse_pddl, unparse_pddl  # noqa: E402

DEFAULT_PACK_PATH = os.path.join(REPO_ROOT, "packs", "finance_banking_v1.json")
# Written next to every shuffled instance so a resumed run can tell whether the
# on-disk permutation was produced by the requested seed.  ``benchmark_builder``
# reads the same marker.
SHUFFLE_MARKER = "shuffle.json"
MANIFEST_FIELDS = [
    "source",
    "target",
    "seed",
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
    """Permute typed object declarations, grouped under a single ``- type``.

    The declarations are first sorted into a canonical order so the seeded
    permutation depends only on ``(seed, instance_key)`` and not on the current
    presentation order.  That makes repeated application with the same seed
    idempotent.  Objects are then collected per type so the serialiser emits
    one ``obj1 obj2 ... - type`` line per type instead of one line per object.
    The relative order inside a type stays random.
    """
    pairs = _split_typed_objects(section[1:])
    pairs.sort()
    rng.shuffle(pairs)

    grouped: Dict[str, List[str]] = {}
    for name, type_name in pairs:
        grouped.setdefault(type_name, []).append(name)

    shuffled: List[Any] = [section[0]]
    for type_name, names in grouped.items():
        shuffled.extend(names)
        shuffled.extend(["-", type_name])
    return shuffled


def _shuffle_facts(section: List[Any], rng: random.Random) -> List[Any]:
    """Permute ``:init`` entries, keeping each fact intact.

    Canonical sorting before the permutation makes the result independent of
    the input order and idempotent for a fixed seed.
    """
    facts = list(section[1:])
    facts.sort(key=_canon_fact)
    rng.shuffle(facts)
    return [section[0]] + facts


def _shuffle_domain(ast: List[Any], rng: random.Random) -> Tuple[List[Any], int, int]:
    """Permute ``:predicates`` declarations and ``:action`` blocks.

    Both lists are canonically sorted before the seeded permutation, so the
    result does not depend on the order they happen to be in on disk.
    """
    predicates = _section(ast, ":predicates")
    predicate_count = 0
    if predicates is not None and len(predicates) > 1:
        declarations = list(predicates[1:])
        declarations.sort(key=_canon_fact)
        rng.shuffle(declarations)
        predicates[:] = [predicates[0]] + declarations
        predicate_count = len(declarations)

    action_indexes = [
        index for index, node in enumerate(ast)
        if isinstance(node, list) and node and node[0] == ":action"
    ]
    actions = [ast[index] for index in action_indexes]
    actions.sort(key=lambda node: str(node[1]) if len(node) > 1 else "")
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


def _sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _write_marker(
    directory: str,
    *,
    seed: int,
    shuffle_domain: bool,
    instance_key: str,
    domain_sha256: str,
    problem_sha256: str,
    details: Dict[str, Any],
    source_domain_sha256: Optional[str] = None,
    source_problem_sha256: Optional[str] = None,
) -> None:
    """Record the permutation parameters next to the shuffled PDDL files."""
    payload: Dict[str, Any] = {
        "status": "ok",
        "seed": seed,
        "shuffle_domain": bool(shuffle_domain),
        "instance_key": instance_key,
        "domain_sha256": domain_sha256,
        "problem_sha256": problem_sha256,
        "objects": details.get("objects", ""),
        "init_facts": details.get("init_facts", ""),
        "predicates": details.get("predicates", ""),
        "actions": details.get("actions", ""),
        "mapping_stable": details.get("mapping_stable", ""),
    }
    if source_domain_sha256 is not None:
        payload["source_domain_sha256"] = source_domain_sha256
    if source_problem_sha256 is not None:
        payload["source_problem_sha256"] = source_problem_sha256
    _write(
        os.path.join(directory, SHUFFLE_MARKER),
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def _marker_matches(
    marker: Optional[Dict[str, Any]],
    *,
    seed: int,
    shuffle_domain: bool,
    instance_key: str,
    domain_path: str,
    problem_path: str,
    source_domain_path: Optional[str] = None,
    source_problem_path: Optional[str] = None,
) -> bool:
    """Whether an existing target was produced with exactly these parameters."""
    if not marker or marker.get("status") != "ok":
        return False
    if str(marker.get("seed")) != str(seed):
        return False
    if _as_bool(marker.get("shuffle_domain")) != bool(shuffle_domain):
        return False
    if str(marker.get("instance_key")) != str(instance_key):
        return False
    if not os.path.isfile(domain_path) or not os.path.isfile(problem_path):
        return False
    if marker.get("domain_sha256") != _sha256(domain_path):
        return False
    if marker.get("problem_sha256") != _sha256(problem_path):
        return False
    if (
        source_domain_path is not None
        and marker.get("source_domain_sha256") != _sha256(source_domain_path)
    ):
        return False
    if (
        source_problem_path is not None
        and marker.get("source_problem_sha256") != _sha256(source_problem_path)
    ):
        return False
    return True


def _shuffle_asts(
    domain_ast: List[Any],
    problem_ast: List[Any],
    *,
    seed: int,
    instance_key: str,
    shuffle_domain: bool,
    check_mapping: bool,
    pack_path: Optional[str],
) -> Tuple[Optional[List[Any]], Optional[List[Any]], Dict[str, Any]]:
    """Shuffle the ASTs and validate that the planning task is unchanged.

    Returns ``(shuffled_domain, shuffled_problem, details)``.  On failure the
    first two values are ``None`` and ``details['error']`` explains why.
    """
    rng_problem = random.Random(f"{seed}:problem:{instance_key}")
    rng_domain = random.Random(f"{seed}:domain:{instance_key}")
    original = structure_signature(domain_ast, problem_ast)

    shuffled_domain = copy.deepcopy(domain_ast)
    if shuffle_domain:
        shuffled_domain, predicate_count, action_count = _shuffle_domain(
            shuffled_domain, rng_domain
        )
    else:
        predicates = _section(shuffled_domain, ":predicates")
        predicate_count = len(predicates[1:]) if predicates else 0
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
        changed = [
            name for name in original
            if original[name] != shuffled_signature.get(name)
        ]
        return None, None, {"error": f"structure changed: {', '.join(changed)}"}

    mapping_stable: Any = ""
    if check_mapping:
        from step_generator.semantic_mapper import build_mapping, extract_profile, load_pack

        pack = load_pack(pack_path)
        before = build_mapping(
            extract_profile(domain_ast, problem_ast), pack
        ).to_dict()
        after = build_mapping(
            extract_profile(shuffled_domain, shuffled_problem), pack
        ).to_dict()
        for category in (
            "domain", "problem", "types", "predicates", "actions",
            "constants", "objects", "variables",
        ):
            if before.get(category) != after.get(category):
                return None, None, {
                    "error": f"semantic mapping changed: {category}"
                }
        mapping_stable = True

    details = {
        "error": "",
        "objects": len(original["objects"]),
        "init_facts": len(original["init"]),
        "predicates": predicate_count,
        "actions": action_count,
        "mapping_stable": mapping_stable,
    }
    return shuffled_domain, shuffled_problem, details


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
        "seed": seed,
        "shuffle_domain": bool(shuffle_domain),
        "instance_key": "",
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

    key = instance_key or os.path.basename(os.path.normpath(source_dir))
    record["instance_key"] = key
    target_domain_path = os.path.join(target_dir, "domain.pddl")
    target_problem_path = os.path.join(target_dir, "problem.pddl")
    marker = _load_json(os.path.join(target_dir, SHUFFLE_MARKER))
    if not force and _marker_matches(
        marker,
        seed=seed,
        shuffle_domain=shuffle_domain,
        instance_key=key,
        domain_path=target_domain_path,
        problem_path=target_problem_path,
        source_domain_path=domain_path,
        source_problem_path=problem_path,
    ):
        marker = marker or {}
        record.update(
            {
                "status": "cached",
                "objects": marker.get("objects", 0),
                "init_facts": marker.get("init_facts", 0),
                "predicates": marker.get("predicates", 0),
                "actions": marker.get("actions", 0),
                "mapping_stable": marker.get("mapping_stable", ""),
            }
        )
        return record

    domain_ast = parse_pddl(_read(domain_path))
    problem_ast = parse_pddl(_read(problem_path))
    shuffled_domain, shuffled_problem, details = _shuffle_asts(
        domain_ast,
        problem_ast,
        seed=seed,
        instance_key=key,
        shuffle_domain=shuffle_domain,
        check_mapping=check_mapping,
        pack_path=pack_path,
    )
    if shuffled_domain is None or shuffled_problem is None:
        record["error"] = details["error"]
        return record

    os.makedirs(target_dir, exist_ok=True)
    # Keep every non-PDDL artefact (gold plan, expander metadata) untouched.
    for name in os.listdir(source_dir):
        source_path = os.path.join(source_dir, name)
        target_path = os.path.join(target_dir, name)
        if not os.path.isfile(source_path):
            continue
        if name in ("domain.pddl", "problem.pddl", SHUFFLE_MARKER):
            continue
        shutil.copy2(source_path, target_path)

    _write(target_domain_path, unparse_pddl(shuffled_domain))
    _write(target_problem_path, unparse_pddl(shuffled_problem))
    _write_marker(
        target_dir,
        seed=seed,
        shuffle_domain=shuffle_domain,
        instance_key=key,
        domain_sha256=_sha256(target_domain_path),
        problem_sha256=_sha256(target_problem_path),
        details=details,
        source_domain_sha256=_sha256(domain_path),
        source_problem_sha256=_sha256(problem_path),
    )

    record.update(
        {
            "status": "ok",
            "objects": details["objects"],
            "init_facts": details["init_facts"],
            "predicates": details["predicates"],
            "actions": details["actions"],
            "mapping_stable": details["mapping_stable"],
        }
    )
    return record


def shuffle_in_place(
    directory: str,
    *,
    seed: int = 42,
    shuffle_domain: bool = False,
    check_mapping: bool = False,
    pack_path: Optional[str] = DEFAULT_PACK_PATH,
    instance_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Shuffle ``directory`` in place, rewriting only PDDL presentation order.

    Unlike :func:`shuffle_instance` this keeps the instance in its build
    location, so expansion caches, gold plans and ``expander_result.json`` stay
    valid.  The domain file is rewritten only when ``shuffle_domain`` is set.
    Canonical sorting inside :func:`_shuffle_asts` makes repeated calls with the
    same seed idempotent and a call with a new seed equal to a fresh shuffle of
    the original instance.  The resulting ``shuffle.json`` records the seed.
    """
    record: Dict[str, Any] = {
        "source": directory,
        "target": directory,
        "seed": seed,
        "shuffle_domain": bool(shuffle_domain),
        "instance_key": "",
        "status": "failed",
        "objects": 0,
        "init_facts": 0,
        "predicates": 0,
        "actions": 0,
        "error": "",
        "mapping_stable": "",
    }
    domain_path = os.path.join(directory, "domain.pddl")
    problem_path = os.path.join(directory, "problem.pddl")
    if not os.path.isfile(domain_path) or not os.path.isfile(problem_path):
        record["error"] = "missing domain.pddl/problem.pddl"
        return record

    key = instance_key or os.path.basename(os.path.normpath(directory))
    record["instance_key"] = key
    domain_ast = parse_pddl(_read(domain_path))
    problem_ast = parse_pddl(_read(problem_path))
    shuffled_domain, shuffled_problem, details = _shuffle_asts(
        domain_ast,
        problem_ast,
        seed=seed,
        instance_key=key,
        shuffle_domain=shuffle_domain,
        check_mapping=check_mapping,
        pack_path=pack_path,
    )
    if shuffled_domain is None or shuffled_problem is None:
        record["error"] = details["error"]
        return record

    if shuffle_domain:
        _write(domain_path, unparse_pddl(shuffled_domain))
    _write(problem_path, unparse_pddl(shuffled_problem))
    _write_marker(
        directory,
        seed=seed,
        shuffle_domain=shuffle_domain,
        instance_key=key,
        domain_sha256=_sha256(domain_path),
        problem_sha256=_sha256(problem_path),
        details=details,
    )

    record.update(
        {
            "status": "ok",
            "objects": details["objects"],
            "init_facts": details["init_facts"],
            "predicates": details["predicates"],
            "actions": details["actions"],
            "mapping_stable": details["mapping_stable"],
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

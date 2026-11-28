"""Extra semantic checks (P2/P3) for the pipeline validation run.

`semantic_validate` already proves that the mapping is a rename-only
bijection (V1--V6).  This module adds the "does the name still mean the same
thing" layer from ``spec/changes/full_pipeline_validation.md``:

* P2.1 round-trip of every mapped symbol;
* P2.2 attributes embedded in task/worker/department names survive;
* P2.3 plan order and stage order inside a chain;
* P2.4 clone <-> channel pairs are consistent;
* P3.1--P3.3 predicate meaning, object identity and type hierarchy.

Every check returns a list of issue dictionaries; an empty list means OK.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pddl_parser import parse_pddl
from step_generator.semantic_mapper import (
    Mapping,
    case_qualifier,
    invert_mapping,
    parse_typed_items,
    stage_verb,
)

# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

_PLAN_LINE_RE = re.compile(r"^\s*(?:\d+:\s*)?\(([^()]*)\)")
_STEP_RE = re.compile(r"_step_(\d+)")


def load_mapping(path: str) -> Mapping:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return Mapping(
        domain=dict(data.get("domain", {})),
        problem=dict(data.get("problem", {})),
        types=dict(data.get("types", {})),
        predicates=dict(data.get("predicates", {})),
        actions=dict(data.get("actions", {})),
        constants=dict(data.get("constants", {})),
        objects=dict(data.get("objects", {})),
        variables=dict(data.get("variables", {})),
        predicate_registers=dict(data.get("predicate_registers", {})),
        fallbacks=list(data.get("fallbacks", [])),
        pack_id=data.get("pack_id", ""),
        pack_version=str(data.get("pack_version", "")),
    )


def read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def parse_plan(text: str) -> List[Tuple[str, ...]]:
    steps: List[Tuple[str, ...]] = []
    for line in text.splitlines():
        match = _PLAN_LINE_RE.match(line)
        if match:
            tokens = match.group(1).split()
            if tokens:
                steps.append(tuple(tokens))
    return steps


def _section(ast: Any, name: str) -> Optional[List[Any]]:
    for item in ast[1:]:
        if isinstance(item, list) and item and item[0] == name:
            return item
    return None


def _typed_map(section: Optional[List[Any]]) -> Dict[str, str]:
    if not section or len(section) < 2:
        return {}
    return {item.name: item.type for item in parse_typed_items(section[1:])}


def _init_facts(problem_ast: Any) -> List[List[Any]]:
    section = _section(problem_ast, ":init")
    if not section:
        return []
    return [item for item in section[1:] if isinstance(item, list) and item]


def _predicate_arity(domain_ast: Any) -> Dict[str, int]:
    section = _section(domain_ast, ":predicates")
    result: Dict[str, int] = {}
    if not section:
        return result
    for item in section[1:]:
        if isinstance(item, list) and item:
            result[item[0]] = len(item) - 1
    return result


def _action_preconditions(domain_ast: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for item in domain_ast[1:]:
        if isinstance(item, list) and item and item[0] == ":action":
            name = item[1]
            precondition = None
            for index, token in enumerate(item):
                if token == ":precondition" and index + 1 < len(item):
                    precondition = item[index + 1]
            result[name] = precondition
    return result


def _walk_atoms(node: Any) -> Iterable[List[Any]]:
    """Yield every non-logical atom (list whose head is a symbol)."""
    if not isinstance(node, list):
        return
    if not node:
        return
    head = node[0]
    if isinstance(head, str) and head.lower() not in {
        "and", "or", "not", "imply", "forall", "exists", "when",
    }:
        # Predicate atom, but skip parameter declarations like [?x, '-', type].
        if not (len(node) == 3 and node[1] == "-"):
            yield node
        return
    for child in node[1:]:
        yield from _walk_atoms(child)


def _step_number(name: str) -> Optional[int]:
    match = _STEP_RE.search(name)
    return int(match.group(1)) if match else None


def _stage_of(name: str, pack: Dict[str, Any], patterns: Dict[str, str]) -> Optional[str]:
    """Infer the workflow stage encoded in an *abstract* object name."""
    stage_names = pack["stage_names"]
    family_a = re.match(patterns["phase_branch_task"], name)
    if family_a:
        index = int(family_a.group(1)) - 1
        if 0 <= index < len(stage_names):
            return stage_names[index]
        return stage_names[-1]
    family_b = re.match(patterns["department_stage_token"], name)
    if family_b:
        return pack["stage_aliases"].get(family_b.group(2), family_b.group(2))
    return None


def _issue(check: str, message: str, **extra: Any) -> Dict[str, Any]:
    payload = {"check": check, "message": message}
    payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# P2.1 -- round-trip
# ---------------------------------------------------------------------------

def check_roundtrip(mapping: Mapping, pack: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    inverse = invert_mapping(mapping)
    categories = {
        "domain": (mapping.domain, inverse.domain),
        "problem": (mapping.problem, inverse.problem),
        "types": (mapping.types, inverse.types),
        "predicates": (mapping.predicates, inverse.predicates),
        "actions": (mapping.actions, inverse.actions),
        "constants": (mapping.constants, inverse.constants),
        "objects": (mapping.objects, inverse.objects),
        "variables": (mapping.variables, inverse.variables),
    }
    for category, (forward, backward) in categories.items():
        for source, target in forward.items():
            if backward.get(target) != source:
                issues.append(_issue(
                    "P2.1",
                    f"{category}: {source!r} -> {target!r} does not round-trip",
                ))
    return issues


# ---------------------------------------------------------------------------
# P2.2 -- embedded attributes
# ---------------------------------------------------------------------------

def check_embedded_attributes(
    mapping: Mapping,
    pack: Dict[str, Any],
    abstract_types: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    patterns = pack["source_patterns"]
    naming = pack["naming"]
    stage_names = pack["stage_names"]
    pairs = pack["handler_channel_pairs"]
    lexicons = pack["segment_lexicon"]
    aliases = pack["stage_aliases"]
    taxonomy = pack["type_taxonomy"]
    ext_type_pattern = patterns["ext_type"]

    for source, target in mapping.objects.items():
        family_a = re.match(patterns["phase_branch_task"], source)
        if family_a:
            phase = int(family_a.group(1))
            branch = int(family_a.group(2))
            token = family_a.group(3)
            stage = stage_names[phase - 1] if 0 <= phase - 1 < len(stage_names) \
                else stage_names[-1]
            expected_parts = [stage, f"case_{case_qualifier(pack, branch)}"]
            if token in ("start", "end"):
                expected_parts.append(naming["open_step"] if token == "start"
                                      else naming["close_step"])
            else:
                number = int(token)
                expected_parts.append(
                    naming["open_step"] if number == 0
                    else stage_verb(pack, stage, number)
                )
            for part in expected_parts:
                if part not in target:
                    issues.append(_issue(
                        "P2.2",
                        f"object {source!r} -> {target!r} lost {part!r}",
                        source=source, target=target, part=part,
                    ))
            continue

        family_b = re.match(patterns["department_stage_token"], source)
        if family_b:
            department = lexicons.get(family_b.group(1), family_b.group(1))
            stage = aliases.get(family_b.group(2), family_b.group(2))
            token = family_b.group(3)
            if department not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost department {department!r}",
                    source=source, target=target,
                ))
            if stage not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost stage {stage!r}",
                    source=source, target=target,
                ))
            if token.startswith("s") and token[1:].isdigit():
                verb = stage_verb(pack, stage, int(token[1:]))
                if verb not in target:
                    issues.append(_issue(
                        "P2.2",
                        f"object {source!r} -> {target!r} lost step {token!r}",
                        source=source, target=target,
                    ))
            elif token == "start" and naming["open_step"] not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost open marker",
                    source=source, target=target,
                ))
            elif token == "end" and naming["close_step"] not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost close marker",
                    source=source, target=target,
                ))
            continue

        worker = re.match(patterns["worker_step"], source)
        if worker:
            roles = list(pack.get("worker_roles") or ["case_officer"])
            role = roles[(int(worker.group(1)) - 1) % len(roles)]
            if role not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost worker {worker.group(1)!r}",
                    source=source, target=target,
                ))
            number = int(worker.group(2))
            label = naming["open_step"] if number == 0 \
                else stage_verb(pack, "generic", number)
            if label not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost step",
                    source=source, target=target,
                ))
            continue

        main = re.match(patterns["main_step"], source)
        if main:
            number = int(main.group(1))
            label = naming["open_step"] if number == 0 \
                else stage_verb(pack, "generic", number)
            if label not in target:
                issues.append(_issue(
                    "P2.2",
                    f"object {source!r} -> {target!r} lost main step",
                    source=source, target=target,
                ))
            continue

        mode = re.match(patterns["mode"], source)
        if mode and pairs:
            expected = pairs[int(mode.group(1)) % len(pairs)][1]
            if target != expected:
                issues.append(_issue(
                    "P2.2",
                    f"mode {source!r} -> {target!r}, expected channel {expected!r}",
                    source=source, target=target,
                ))

    for source, target in mapping.types.items():
        if not re.match(ext_type_pattern, source):
            continue
        depth = 0
        current = abstract_types.get(source) if abstract_types else None
        seen = set()
        while current and re.match(ext_type_pattern, current) and current not in seen:
            seen.add(current)
            depth += 1
            current = abstract_types.get(current) if abstract_types else None
        pool = taxonomy.get(str(depth), [])
        if pool and target.split("_specialized")[0] not in pool:
            issues.append(_issue(
                "P2.2",
                f"type {source!r} -> {target!r} is not in taxonomy depth {depth}",
                source=source, target=target,
            ))
    return issues


# ---------------------------------------------------------------------------
# P2.3 -- order inside chains
# ---------------------------------------------------------------------------

def check_chain_order(
    mapping: Mapping,
    abstract_domain_ast: Any,
    abstract_problem_ast: Any,
    abstract_plan: List[Tuple[str, ...]],
    pack: Dict[str, Any],
    allow_repeats: bool = False,
) -> List[Dict[str, Any]]:
    """Check that names and plan order agree with the graph edges.

    Edges come from ``next_task`` / ``transition_mode`` in ``:init``.  A task
    may be executed several times (producer-consumer cycles), so the plan
    order is checked as "the predecessor is completed before the successor is
    completed", with cycles recorded rather than treated as failures.
    """
    issues: List[Dict[str, Any]] = []
    patterns = pack["source_patterns"]
    stage_names = pack["stage_names"]

    facts = _init_facts(abstract_problem_ast)
    edges: List[Tuple[str, str]] = []
    for fact in facts:
        if fact[0] in ("next_task", "transition_mode") and len(fact) >= 3:
            edges.append((fact[1], fact[2]))

    objects = set(mapping.objects) | set(mapping.constants)
    edges = [(a, b) for a, b in edges if a in objects and b in objects]

    # Name-level monotonicity.
    for a, b in edges:
        step_a, step_b = _step_number(a), _step_number(b)
        if step_a is not None and step_b is not None and step_b < step_a:
            issues.append(_issue(
                "P2.3",
                f"edge {a!r} -> {b!r} goes backwards in step numbers",
                source=a, target=b,
            ))
        stage_a = _stage_of(a, pack, patterns)
        stage_b = _stage_of(b, pack, patterns)
        if stage_a in stage_names and stage_b in stage_names:
            if stage_names.index(stage_b) < stage_names.index(stage_a):
                issues.append(_issue(
                    "P2.3",
                    f"edge {a!r} -> {b!r} goes backwards in stages",
                    source=a, target=b,
                ))

    # Plan-level validity.
    if allow_repeats:
        # Producer-consumer cycles restart at step 0; between restarts the
        # step numbers of each worker/main chain must only grow.  A reset
        # action (``execute_main_and_reset``-like) may lower the number of
        # the worker it resets.
        last_step: Dict[str, int] = {}
        reset_workers: Set[str] = set()
        for step in abstract_plan:
            if len(step) < 3:
                continue
            action, previous, target = step[0], step[1], step[2]
            if len(step) > 3:
                reset_workers.update(
                    re.sub(r"_step_\d+.*$", "", item) for item in step[3:]
                )
            number = _step_number(target)
            if number is None:
                continue
            worker = re.sub(r"_step_\d+.*$", "", target)
            if worker in last_step:
                previous = last_step[worker]
                # Suboptimal datasets contain shortcut edges, so a chain may
                # legally skip steps (2 -> 4).  Only a backwards move is an
                # error; a reset to 0 or an explicit reset worker may lower it.
                if number != 0 and number <= previous:
                    if not (number < previous and worker in reset_workers):
                        issues.append(_issue(
                            "P2.3",
                            f"worker chain {worker!r} goes backwards from step "
                            f"{previous} to {number}",
                            task=target,
                        ))
            last_step[worker] = number
        return issues

    completed = {
        fact[1] for fact in facts
        if fact and fact[0] == "task_completed" and len(fact) == 2
    }
    task_objects = set(mapping.objects)
    executed: List[str] = []
    for action, *args in abstract_plan:
        if len(args) < 2:
            continue
        previous, target = args[0], args[1]
        if previous not in task_objects:
            # phase/location transitions use constants, not tasks
            continue
        if previous not in completed:
            issues.append(_issue(
                "P2.3",
                f"plan executes {action} on incomplete task {previous!r}",
                action=action, task=previous,
            ))
        completed.add(target)
        executed.append(target)

    # No task may be executed twice in an acyclic topology.
    duplicates = {name for name in executed if executed.count(name) > 1}
    if duplicates:
        issues.append(_issue(
            "P2.3",
            f"tasks executed more than once in an acyclic instance: {sorted(duplicates)[:5]}",
            duplicates=sorted(duplicates)[:5],
        ))
    return issues


def _is_cyclic_dir(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return (
        "experiment_producer_consumer" in normalized
        or "cycles" in normalized
        or "cyclic" in normalized
    )


# ---------------------------------------------------------------------------
# P2.4 -- clone <-> channel consistency
# ---------------------------------------------------------------------------

def check_clone_channel_pairs(
    mapping: Mapping,
    abstract_problem_ast: Any,
    abstract_plan: List[Tuple[str, ...]],
    semantic_problem_ast: Any,
    semantic_domain_ast: Any,
    pack: Dict[str, Any],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    patterns = pack["source_patterns"]
    pairs = pack["handler_channel_pairs"]

    for source, target in mapping.actions.items():
        match = re.match(patterns["clone"], source)
        if match and pairs:
            expected = pairs[int(match.group(2)) % len(pairs)][0]
            if target != expected:
                issues.append(_issue(
                    "P2.4",
                    f"clone {source!r} -> {target!r}, expected handler {expected!r}",
                    source=source, target=target,
                ))

    # The init channel of every routed edge must equal the clone's channel.
    semantic_facts = _init_facts(semantic_problem_ast)
    channels: Dict[Tuple[str, str], str] = {}
    for fact in semantic_facts:
        if len(fact) == 4 and fact[0] not in (
            "next_task", "next_step", "transition_mode",
        ):
            # transition_channel-like predicate: (pred a b channel)
            channels[(fact[1], fact[2])] = fact[3]

    abstract_facts = _init_facts(abstract_problem_ast)
    edge_modes: Dict[Tuple[str, str], str] = {}
    for fact in abstract_facts:
        if fact[0] == "transition_mode" and len(fact) == 4:
            edge_modes[(fact[1], fact[2])] = fact[3]

    plan_modes: Dict[Tuple[str, str], str] = {}
    for step in abstract_plan:
        if len(step) >= 3:
            plan_modes[(step[1], step[2])] = step[0]

    for (a, b), mode in edge_modes.items():
        match = re.match(patterns["mode"], mode)
        if not match or not pairs:
            continue
        index = int(match.group(1)) % len(pairs)
        handler, channel = pairs[index]
        semantic_pair = (mapping.objects.get(a, a), mapping.objects.get(b, b))
        actual = channels.get(semantic_pair)
        if actual is not None and actual != channel:
            issues.append(_issue(
                "P2.4",
                f"edge {a!r}->{b!r} uses channel {actual!r}, expected {channel!r}",
                source=a, target=b,
            ))
        used_action = plan_modes.get((a, b))
        used_action = mapping.actions.get(used_action, used_action)
        if used_action is not None and used_action != handler and not used_action.startswith(handler):
            issues.append(_issue(
                "P2.4",
                f"edge {a!r}->{b!r} executed by {used_action!r}, expected {handler!r}",
                source=a, target=b,
            ))

    # Every clone precondition must mention its own channel.
    preconditions = _action_preconditions(semantic_domain_ast)
    for source, target in mapping.actions.items():
        match = re.match(patterns["clone"], source)
        if not match or not pairs:
            continue
        channel = pairs[int(match.group(2)) % len(pairs)][1]
        precondition = preconditions.get(target)
        if precondition is None:
            issues.append(_issue(
                "P2.4", f"clone action {target!r} is missing from the domain"
            ))
            continue
        atoms = list(_walk_atoms(precondition))
        channel_atoms = [atom for atom in atoms if channel in atom]
        if not channel_atoms:
            issues.append(_issue(
                "P2.4",
                f"clone action {target!r} does not require channel {channel!r}",
                action=target,
            ))
    return issues


# ---------------------------------------------------------------------------
# P3 -- predicates and types
# ---------------------------------------------------------------------------

def check_predicates(
    mapping: Mapping,
    abstract_domain_ast: Any,
    abstract_problem_ast: Any,
    semantic_domain_ast: Any,
    semantic_problem_ast: Any,
    abstract_plan: List[Tuple[str, ...]],
    pack: Dict[str, Any],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    patterns = pack["source_patterns"]
    ext_pred_pattern = patterns["ext_pred"]

    abstract_predicates = _predicate_arity(abstract_domain_ast)
    semantic_predicates = _predicate_arity(semantic_domain_ast)
    abstract_facts = _init_facts(abstract_problem_ast)
    semantic_facts = _init_facts(semantic_problem_ast)

    # P3.1 name belongs to the right register pool.
    preconditions = _action_preconditions(abstract_domain_ast)
    used_in_precondition = set()
    for precondition in preconditions.values():
        for atom in _walk_atoms(precondition):
            used_in_precondition.add(atom[0])

    requirement = set(pack["requirement_predicates"])
    background = set(pack["background_predicates"])
    for source, target in mapping.predicates.items():
        if not re.match(ext_pred_pattern, source):
            continue
        register = mapping.predicate_registers.get(source)
        expected_register = "requirement" if source in used_in_precondition else "background"
        if register != expected_register:
            issues.append(_issue(
                "P3.1",
                f"predicate {source!r} register is {register!r}, expected {expected_register!r}",
                source=source,
            ))
        pool = requirement if expected_register == "requirement" else background
        if target.split("_b")[0] not in pool and target not in pool:
            issues.append(_issue(
                "P3.1",
                f"predicate {source!r} -> {target!r} is not in the {expected_register} pool",
                source=source, target=target,
            ))

    # P3.1 init facts keep their object and precondition facts match the plan.
    abstract_fact_set = {
        (fact[0], *fact[1:]) for fact in abstract_facts if fact and isinstance(fact[0], str)
    }
    semantic_fact_set = {
        (fact[0], *fact[1:]) for fact in semantic_facts if fact and isinstance(fact[0], str)
    }
    for fact in abstract_facts:
        if not fact or not isinstance(fact[0], str):
            continue
        if not re.match(ext_pred_pattern, fact[0]):
            continue
        expected = (
            mapping.predicates.get(fact[0], fact[0]),
            *(mapping.objects.get(arg, mapping.constants.get(arg, arg)) for arg in fact[1:]),
        )
        if expected not in semantic_fact_set:
            issues.append(_issue(
                "P3.1",
                f"init fact {fact!r} was not mapped to {expected!r}",
                fact=list(fact),
            ))

    # Every declared predicate is actually used somewhere.
    used_heads = {fact[0] for fact in abstract_facts if fact}
    for precondition in preconditions.values():
        used_heads.update(atom[0] for atom in _walk_atoms(precondition))
    goal = _section(abstract_problem_ast, ":goal")
    if goal:
        used_heads.update(atom[0] for atom in _walk_atoms(goal[1]) if atom)
    for predicate in abstract_predicates:
        if predicate not in used_heads:
            issues.append(_issue(
                "P3.1", f"predicate {predicate!r} is declared but never used",
                predicate=predicate,
            ))

    # Precondition facts must hold in :init for the same object the plan uses.
    semantic_preconditions = _action_preconditions(semantic_domain_ast)
    semantic_init_lookup = set(semantic_fact_set)
    action_parameters: Dict[str, List[str]] = {}
    for item in semantic_domain_ast[1:]:
        if isinstance(item, list) and item and item[0] == ":action":
            for index, token in enumerate(item):
                if token == ":parameters" and index + 1 < len(item):
                    action_parameters[item[1]] = [
                        typed.name for typed in parse_typed_items(item[index + 1])
                    ]
    reverse_actions = {target: source for source, target in mapping.actions.items()}
    for step in abstract_plan:
        action, *args = step
        target_action = mapping.actions.get(action)
        if target_action is None:
            continue
        precondition = semantic_preconditions.get(target_action)
        if precondition is None:
            continue
        params = action_parameters.get(target_action, [])
        binding = dict(zip(params, args))
        for atom in _walk_atoms(precondition):
            if not atom or not isinstance(atom[0], str):
                continue
            if atom[0] not in mapping.predicates.values():
                continue
            source_predicate = next(
                (src for src, dst in mapping.predicates.items() if dst == atom[0]),
                None,
            )
            if source_predicate is None or not re.match(ext_pred_pattern, source_predicate):
                continue
            concrete = []
            for argument in atom[1:]:
                if argument in binding:
                    concrete.append(mapping.objects.get(binding[argument], binding[argument]))
                else:
                    concrete.append(argument)
            if (atom[0], *concrete) not in semantic_init_lookup:
                issues.append(_issue(
                    "P3.1",
                    f"{target_action}{tuple(concrete)} is required but absent from :init",
                    action=target_action,
                ))

    # P3.2 base predicates keep their arity.
    for source, target in mapping.predicates.items():
        if re.match(ext_pred_pattern, source):
            continue
        if source not in abstract_predicates:
            continue
        if semantic_predicates.get(target) != abstract_predicates[source]:
            issues.append(_issue(
                "P3.2",
                f"predicate {source!r} -> {target!r} changed arity "
                f"{abstract_predicates[source]} -> {semantic_predicates.get(target)}",
                source=source, target=target,
            ))

    return issues


def check_types(
    mapping: Mapping,
    abstract_problem_ast: Any,
    semantic_problem_ast: Any,
    abstract_domain_ast: Any,
    semantic_domain_ast: Any,
    pack: Dict[str, Any],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    abstract_objects = _typed_map(_section(abstract_problem_ast, ":objects"))
    semantic_objects = _typed_map(_section(semantic_problem_ast, ":objects"))

    for name, abstract_type in abstract_objects.items():
        target_name = mapping.objects.get(name)
        if target_name is None:
            continue
        expected_type = mapping.types.get(abstract_type, abstract_type)
        actual_type = semantic_objects.get(target_name)
        if actual_type != expected_type:
            issues.append(_issue(
                "P3.3",
                f"object {name!r} -> {target_name!r} has type {actual_type!r}, "
                f"expected {expected_type!r}",
                source=name, target=target_name,
            ))

    # The type hierarchy is preserved through the mapping.
    abstract_types = _typed_map(_section(abstract_domain_ast, ":types"))
    semantic_types = _typed_map(_section(semantic_domain_ast, ":types"))
    for source, target in mapping.types.items():
        expected_parent = mapping.types.get(abstract_types.get(source), abstract_types.get(source))
        if expected_parent is None:
            continue
        if semantic_types.get(target) != expected_parent:
            issues.append(_issue(
                "P3.3",
                f"type {source!r} -> {target!r} has parent "
                f"{semantic_types.get(target)!r}, expected {expected_parent!r}",
                source=source, target=target,
            ))
    return issues


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def run_semantic_checks(
    abstract_dir: str,
    semantic_dir: str,
    pack: Dict[str, Any],
) -> List[Dict[str, Any]]:
    mapping_path = os.path.join(semantic_dir, "mapping.json")
    if not os.path.exists(mapping_path):
        return [_issue("P2/P3", "mapping.json is missing")]
    mapping = load_mapping(mapping_path)

    abstract_domain_ast = parse_pddl(read(os.path.join(abstract_dir, "domain.pddl")))
    abstract_problem_ast = parse_pddl(read(os.path.join(abstract_dir, "problem.pddl")))
    semantic_domain_ast = parse_pddl(read(os.path.join(semantic_dir, "domain.pddl")))
    semantic_problem_ast = parse_pddl(read(os.path.join(semantic_dir, "problem.pddl")))
    abstract_plan = parse_plan(read(os.path.join(abstract_dir, "gold_plan.txt")))

    issues: List[Dict[str, Any]] = []
    issues += check_roundtrip(mapping, pack)
    issues += check_embedded_attributes(
        mapping, pack,
        _typed_map(_section(abstract_domain_ast, ":types")),
    )
    issues += check_chain_order(
        mapping, abstract_domain_ast, abstract_problem_ast, abstract_plan, pack,
        allow_repeats=_is_cyclic_dir(abstract_dir),
    )
    issues += check_clone_channel_pairs(
        mapping, abstract_problem_ast, abstract_plan,
        semantic_problem_ast, semantic_domain_ast, pack,
    )
    issues += check_predicates(
        mapping, abstract_domain_ast, abstract_problem_ast,
        semantic_domain_ast, semantic_problem_ast, abstract_plan, pack,
    )
    issues += check_types(
        mapping, abstract_problem_ast, semantic_problem_ast,
        abstract_domain_ast, semantic_domain_ast, pack,
    )
    return issues

"""Exact structural optimizer for the ``producer_consumer`` topology.

The topology has a small main DAG (``main_step_*``) and a set of independent
worker branches.  Every main action needs the leaf of one branch and then
resets that branch to its start (``worker_i_step_0``).  Two consequences make
optimal planning trivial:

* between two resets of a branch, completing its leaf costs exactly the
  shortest worker path from the branch start to the leaf;
* resets of different branches are independent, so every use of a branch can
  be charged independently.

Hence the optimum is a shortest path over the main DAG where entering a main
node ``v`` costs ``1 + d(branch(v))``.  The constructed plan matches that
bound, which proves optimality.  The module also validates the plan with a
small simulator that supports the ADL ``forall/when`` reset used by this
domain.

This is golden-plan generation only; the benchmark tasks are unchanged.
"""

from __future__ import annotations

import heapq
import os
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from step_generator.cyclic_utils import (
    _action_definitions,
    _goal_atoms,
    _init_facts,
    _literals,
    parse_plan_text,
    plan_text,
)


FACT = Tuple[str, ...]
Edge = Tuple[str, str]
Step = List[str]


class StructureError(ValueError):
    """Raised when the task does not have the expected topology."""


# ---------------------------------------------------------------------------
# Facts and action lookup
# ---------------------------------------------------------------------------

def _edges_and_actions(
    init: Set[FACT],
    main: Set[str],
    actions: Dict[str, Any],
) -> Dict[Edge, str]:
    """Map each task-graph edge to the action that traverses it."""
    mapping: Dict[Edge, str] = {}
    for fact in init:
        if fact[0] == "next_task" and len(fact) == 3:
            edge, mode = (fact[1], fact[2]), None
        elif fact[0] == "transition_mode" and len(fact) == 4:
            edge, mode = (fact[1], fact[2]), fact[3]
        else:
            continue
        if edge in mapping:
            raise StructureError(f"duplicate edge {edge}")
        base = (
            "execute_main_and_reset" if edge[1] in main
            else "execute_worker_task"
        )
        if mode is None:
            name = base
        else:
            name = f"{base}_clone_{mode.rsplit('_', 1)[-1]}"
        # A missing action only makes the edge unusable; the computed bound
        # remains admissible, and construction/validation will fail closed.
        mapping[edge] = name if name in actions else ""
    return mapping


def _all_objects(domain: Sequence[Any], problem: Sequence[Any]) -> List[str]:
    names: Set[str] = set()
    for ast in (domain, problem):
        for item in ast:
            if not (isinstance(item, list) and item):
                continue
            if item[0] not in (":objects", ":constants"):
                continue
            for token in item[1:]:
                if (
                    isinstance(token, str)
                    and token != "-"
                    and not token.startswith(":")
                ):
                    names.add(token)
    return sorted(names)


# ---------------------------------------------------------------------------
# Simulator (supports the ADL reset)
# ---------------------------------------------------------------------------

def _instantiate(atom: Sequence[str], binding: Dict[str, str]) -> FACT:
    """Ground a plain atom tuple, leaving constants untouched."""
    return tuple(binding.get(value, value) for value in atom)


def _positive_literals(expr: Any) -> Set[FACT]:
    try:
        return {
            tuple(fact) for kind, fact in _literals(expr) if kind == "pos"
        }
    except ValueError as exc:
        raise StructureError(f"unsupported precondition: {exc}") from exc


def _has_edge_literal(literals: Set[FACT], source: str, target: str) -> bool:
    return any(
        (
            fact[0] == "next_task"
            and fact[1] == source
            and fact[2] == target
        )
        or (
            fact[0] == "transition_mode"
            and fact[1] == source
            and fact[2] == target
        )
        for fact in literals
    )


def _check_reset_effect(effect: Any, next_node: str, leaf: str) -> None:
    """Verify the exact effect schema that makes the cost model sound."""
    children = effect[1:] if isinstance(effect, list) and effect[:1] == ["and"] else [effect]
    adds: List[FACT] = []
    resets: List[Any] = []
    for child in children:
        if not isinstance(child, list) or not child:
            raise StructureError(f"unexpected reset effect: {child}")
        if child[0] == "forall":
            resets.append(child)
        else:
            adds.append(tuple(child))

    if adds != [("task_completed", next_node)]:
        raise StructureError(
            f"reset action must only add task_completed({next_node}): {adds}"
        )
    if len(resets) != 1:
        raise StructureError("reset action must have exactly one forall reset")

    reset = resets[0]
    if (
        len(reset) != 3
        or not isinstance(reset[1], list)
        or len(reset[1]) != 3
        or reset[1][1] != "-"
        or reset[1][2] != "task"
    ):
        raise StructureError(f"unexpected reset quantifier: {reset}")
    variable = reset[1][0]
    body = reset[2]
    if (
        not isinstance(body, list)
        or len(body) != 3
        or body[0] != "when"
        or body[1] != ["belongs_to_branch", variable, leaf]
        or body[2] != ["not", ["task_completed", variable]]
    ):
        raise StructureError(f"unexpected reset body: {body}")


def _added_task_completions(effect: Any) -> List[FACT]:
    if not isinstance(effect, list) or not effect:
        return []
    if effect[0] == "and":
        out: List[FACT] = []
        for child in effect[1:]:
            out.extend(_added_task_completions(child))
        return out
    if effect[0] in ("forall", "when"):
        return _added_task_completions(effect[-1])
    if effect[0] == "not":
        return []
    if effect[0] == "task_completed":
        return [tuple(effect)]
    return []


def _check_action_schema(actions: Dict[str, Any]) -> None:
    """Ensure the domain uses the reset/worker schema the bound relies on.

    Any deviation is rejected before a bound is computed, so the handler fails
    closed instead of accepting a plan against an unsound lower bound.
    """
    for name, (parameters, precondition, effect) in actions.items():
        if name.startswith("execute_main_and_reset"):
            if len(parameters) != 3:
                raise StructureError(f"{name} must take 3 arguments")
            previous, next_node, leaf = parameters
            literals = _positive_literals(precondition)
            required = {
                ("is_main", next_node),
                ("task_completed", previous),
                ("task_completed", leaf),
                ("requires_cycle", next_node, leaf),
            }
            if not required <= literals:
                raise StructureError(f"{name} is missing required preconditions")
            if not _has_edge_literal(literals, previous, next_node):
                raise StructureError(f"{name} has no edge precondition")
            _check_reset_effect(effect, next_node, leaf)
        elif name.startswith("execute_worker_task"):
            if len(parameters) != 2:
                raise StructureError(f"{name} must take 2 arguments")
            previous, next_node = parameters
            literals = _positive_literals(precondition)
            if ("task_completed", previous) not in literals:
                raise StructureError(f"{name} must require task_completed({previous})")
            if ("is_main", next_node) in literals:
                raise StructureError(f"{name} must not target a main node")
            if not _has_edge_literal(literals, previous, next_node):
                raise StructureError(f"{name} has no edge precondition")
            if effect != ["and", ["task_completed", next_node]]:
                raise StructureError(
                    f"{name} must only add task_completed({next_node})"
                )
        elif _added_task_completions(effect):
            raise StructureError(
                f"unexpected action {name} adds task_completed atoms"
            )


def _apply_effect(
    effect: Any,
    binding: Dict[str, str],
    state: Set[FACT],
    objects: Sequence[str],
) -> None:
    if not isinstance(effect, list) or not effect:
        return
    if effect[0] == "and":
        for child in effect[1:]:
            _apply_effect(child, binding, state, objects)
        return
    if effect[0] == "forall":
        declaration, body = effect[1], effect[2]
        variable = declaration[0]
        condition, inner = body[1], body[2]
        for obj in objects:
            local = dict(binding)
            local[variable] = obj
            if all(
                (grounded in state) if kind == "pos" else (grounded not in state)
                for kind, fact in _literals(condition)
                for grounded in [_instantiate(fact, local)]
            ):
                _apply_effect(inner, local, state, objects)
        return
    if effect[0] == "when":
        raise StructureError("'when' outside 'forall' is not supported")
    if effect[0] == "not":
        state.discard(_instantiate(tuple(effect[1]), binding))
        return
    state.add(_instantiate(tuple(effect), binding))


def validate_plan(
    domain: Sequence[Any],
    problem: Sequence[Any],
    steps: Sequence[Sequence[str]],
) -> Tuple[bool, str]:
    """Simulate a grounded plan, including ``forall/when`` reset effects."""
    actions = _action_definitions(domain)
    objects = _all_objects(domain, problem)
    state = set(_init_facts(problem))

    for index, step in enumerate(steps, start=1):
        if not step:
            return False, f"step {index}: empty step"
        name, args = step[0], list(step[1:])
        if name not in actions:
            return False, f"step {index}: unknown action {name}"
        parameters, precondition, effect = actions[name]
        if len(parameters) != len(args):
            return False, (
                f"step {index}: {name} expects {len(parameters)} arguments, "
                f"got {len(args)}"
            )
        binding = dict(zip(parameters, args))
        try:
            literals = _literals(precondition)
        except ValueError as exc:
            return False, f"step {index}: {exc}"
        for kind, fact in literals:
            grounded = _instantiate(fact, binding)
            if kind == "pos" and grounded not in state:
                return False, f"step {index}: precondition failed for {name}"
            if kind != "pos" and grounded in state:
                return False, f"step {index}: precondition failed for {name}"
        try:
            _apply_effect(effect, binding, state, objects)
        except (ValueError, IndexError, KeyError) as exc:
            return False, f"step {index}: cannot apply {name}: {exc}"

    for fact in _goal_atoms(problem):
        if tuple(fact) not in state:
            return False, f"goal not reached: {fact}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Structure analysis
# ---------------------------------------------------------------------------

def _parse_structure(domain: Sequence[Any], problem: Sequence[Any]) -> Dict[str, Any]:
    init = _init_facts(problem)
    actions = _action_definitions(domain)
    _check_action_schema(actions)

    main = {fact[1] for fact in init if len(fact) == 2 and fact[0] == "is_main"}
    completed = {
        fact[1] for fact in init if len(fact) >= 2 and fact[0] == "task_completed"
    }
    requires: Dict[str, Set[str]] = {}
    for fact in init:
        if fact[0] == "requires_cycle" and len(fact) == 3:
            requires.setdefault(fact[1], set()).add(fact[2])

    leaf_nodes: Dict[str, Set[str]] = {}
    node_leaf: Dict[str, str] = {}
    for fact in init:
        if fact[0] != "belongs_to_branch" or len(fact) != 3:
            continue
        node, leaf = fact[1], fact[2]
        if node in node_leaf and node_leaf[node] != leaf:
            raise StructureError(f"{node} belongs to multiple branches")
        node_leaf[node] = leaf
        leaf_nodes.setdefault(leaf, set()).add(node)

    goals = _goal_atoms(problem)
    if len(goals) != 1 or goals[0][0] != "task_completed":
        raise StructureError("goal must be exactly one task_completed atom")
    goal = goals[0][1]

    edges = _edges_and_actions(init, main, actions)

    starts = sorted(
        node
        for node in completed
        if any(source == node and target in main for source, target in edges)
    )
    if len(starts) != 1:
        raise StructureError(
            "expected exactly one initially completed start node with a main edge, "
            f"got {starts}"
        )
    start_main = starts[0]
    if goal not in main:
        raise StructureError("goal is not a main node")
    if start_main == goal:
        raise StructureError("goal is already completed initially")

    if not main or not leaf_nodes:
        raise StructureError("no main nodes or worker branches")

    if completed & set(node_leaf):
        raise StructureError("a branch node is completed in :init")

    branch_start: Dict[str, str] = {}
    leaves_by_prefix: Dict[str, str] = {}
    for leaf in leaf_nodes:
        prefix = leaf.rsplit("_step_", 1)[0]
        if prefix in leaves_by_prefix:
            raise StructureError(
                "branch "
                f"{prefix} has multiple leaves: "
                f"{leaves_by_prefix[prefix]}, {leaf}"
            )
        leaves_by_prefix[prefix] = leaf
        candidate = f"{prefix}_step_0"
        if candidate not in completed:
            raise StructureError(f"branch start {candidate} is not completed")
        if candidate in leaf_nodes[leaf]:
            raise StructureError(f"branch start {candidate} is reset by {leaf}")
        branch_start[leaf] = candidate

    if set(branch_start.values()) & set(node_leaf):
        raise StructureError("a branch start belongs to a reset set")
    extra_completed = completed - {start_main} - set(branch_start.values())
    if extra_completed:
        raise StructureError(
            f"unexpected initially completed tasks: {sorted(extra_completed)}"
        )

    # Structural checks for the decomposition.
    for (source, target), action in edges.items():
        if target in main:
            if source not in main and source != start_main:
                raise StructureError(
                    f"non-main node {source} can complete main node {target}"
                )
            continue
        leaf = node_leaf.get(target)
        if leaf is None:
            raise StructureError(f"worker target {target} is not in a branch")
        if source in main:
            raise StructureError(
                f"main node {source} has a worker edge to {target}"
            )
        if source != branch_start[leaf] and source not in leaf_nodes[leaf]:
            raise StructureError(
                f"edge {source}->{target} crosses branches"
            )
        if not action:
            # Keep the edge for the bound (unusable edges only raise the true
            # optimum), but construction/validation will fail closed.
            continue

    for node, leaves in requires.items():
        if node not in main:
            raise StructureError(f"requires_cycle on non-main node {node}")
        if not leaves:
            raise StructureError(f"main node {node} has no leaf")
        for leaf in leaves:
            if leaf not in leaf_nodes:
                raise StructureError(f"unknown leaf {leaf} for {node}")

    missing = sorted(node for node in main if node != start_main and not requires.get(node))
    if missing:
        raise StructureError(f"main nodes without a leaf: {missing}")

    return {
        "init": init,
        "actions": actions,
        "main": main,
        "requires": requires,
        "leaf_nodes": leaf_nodes,
        "node_leaf": node_leaf,
        "branch_start": branch_start,
        "completed": completed,
        "goal": goal,
        "start_main": start_main,
        "edges": edges,
    }


# ---------------------------------------------------------------------------
# Bounds and plan construction
# ---------------------------------------------------------------------------

def _worker_path(
    start: str,
    leaf: str,
    nodes: Set[str],
    edges: Dict[Edge, str],
) -> Optional[List[Tuple[str, str, str]]]:
    """Shortest path inside one branch, as ``(from, to, action)`` triples."""
    previous: Dict[str, Tuple[str, str]] = {}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for (source, target), action in edges.items():
            if source != current or not action:
                continue
            if target == leaf:
                path = [(current, target, action)]
                node = current
                while node in previous:
                    prev, act = previous[node]
                    path.append((prev, node, act))
                    node = prev
                return list(reversed(path))
            if target in nodes and target not in previous:
                previous[target] = (current, action)
                queue.append(target)
    return None


def _analyse(
    domain: Sequence[Any],
    problem: Sequence[Any],
) -> Dict[str, Any]:
    structure = _parse_structure(domain, problem)
    main = structure["main"]
    requires = structure["requires"]
    edges = structure["edges"]
    branch_start = structure["branch_start"]
    leaf_nodes = structure["leaf_nodes"]

    distances: Dict[str, int] = {}
    paths: Dict[str, List[Tuple[str, str, str]]] = {}
    for leaf, nodes in leaf_nodes.items():
        path = _worker_path(branch_start[leaf], leaf, nodes, edges)
        if path is not None:
            distances[leaf] = len(path)
            paths[leaf] = path

    node_cost: Dict[str, Tuple[int, str]] = {}
    for node, leaves in requires.items():
        options = [
            (distances[leaf], leaf) for leaf in leaves if leaf in distances
        ]
        if options:
            node_cost[node] = min(options)

    start = structure["start_main"]
    goal = structure["goal"]
    distance: Dict[str, int] = {start: 0}
    previous_main: Dict[str, Tuple[str, str]] = {}
    heap: List[Tuple[int, str]] = [(0, start)]
    while heap:
        cost, current = heapq.heappop(heap)
        if cost != distance[current]:
            continue
        for (source, target), action in edges.items():
            if source != current or target not in main or not action:
                continue
            if target not in node_cost:
                continue
            candidate = cost + 1 + node_cost[target][0]
            if candidate < distance.get(target, 10**9):
                distance[target] = candidate
                previous_main[target] = (current, action)
                heapq.heappush(heap, (candidate, target))

    if goal not in distance:
        return {
            "success": False,
            "lower_bound": None,
            "reason": "goal is unreachable in the main graph",
            "structure": structure,
            "node_cost": node_cost,
            "paths": paths,
        }

    main_path: List[Tuple[str, str, str]] = []
    node = goal
    while node != start:
        source, action = previous_main[node]
        main_path.append((source, node, action))
        node = source
    main_path.reverse()

    steps: List[Step] = []
    for source, target, action in main_path:
        leaf = node_cost[target][1]
        for prev, successor, worker_action in paths[leaf]:
            steps.append([worker_action, prev, successor])
        steps.append([action, source, target, leaf])

    valid, message = validate_plan(domain, problem, steps)
    if not valid:
        return {
            "success": False,
            "lower_bound": distance[goal],
            "reason": f"constructed plan is invalid: {message}",
            "structure": structure,
            "node_cost": node_cost,
            "paths": paths,
            "steps": steps,
        }

    if len(steps) != distance[goal]:
        return {
            "success": False,
            "lower_bound": distance[goal],
            "reason": (
                f"constructed plan has {len(steps)} steps, lower bound is "
                f"{distance[goal]}"
            ),
            "structure": structure,
            "node_cost": node_cost,
            "paths": paths,
            "steps": steps,
        }

    return {
        "success": True,
        "steps": len(steps),
        "plan_content": plan_text(steps),
        "lower_bound": distance[goal],
        "reason": "shortest-path lower bound reached by the constructed plan",
        "main_steps": len(main_path),
        "worker_steps": len(steps) - len(main_path),
        "main_path": [
            [source, target, action] for source, target, action in main_path
        ],
        "structure": structure,
        "node_cost": node_cost,
        "paths": paths,
    }


def optimal_plan(
    domain: Sequence[Any],
    problem: Sequence[Any],
) -> Dict[str, Any]:
    """Return a proven-optimal plan for the ``producer_consumer`` task.

    The result always contains ``success``, ``lower_bound`` and ``reason``;
    on success it also has ``steps``, ``plan_content``, ``main_steps`` and
    ``worker_steps``.  A structural mismatch raises ``StructureError``.
    """
    return _analyse(domain, problem)


# ---------------------------------------------------------------------------
# Source-plan fallback
# ---------------------------------------------------------------------------

def rewrite_source_plan(
    input_folder: str,
    domain: Sequence[Any],
    problem: Sequence[Any],
    lower_bound: Optional[int],
) -> Dict[str, Any]:
    """Rewrite the source ``gold_plan.txt`` for the expanded task.

    Source plans use the original action names.  Edges converted to
    ``transition_mode`` need the corresponding ``*_clone_k`` action.  The
    rewritten plan is accepted only if it is valid and matches the bound.
    """
    path = os.path.join(input_folder, "gold_plan.txt")
    if not os.path.exists(path):
        return {
            "success": False,
            "steps": 0,
            "plan_content": "",
            "reason": "source gold_plan.txt is missing",
        }
    if lower_bound is None:
        return {
            "success": False,
            "steps": 0,
            "plan_content": "",
            "reason": "no lower bound for the source plan",
        }

    try:
        structure = _parse_structure(domain, problem)
    except StructureError as exc:
        return {
            "success": False,
            "steps": 0,
            "plan_content": "",
            "reason": f"cannot analyse the structure: {exc}",
        }

    edges = structure["edges"]
    with open(path, "r", encoding="utf-8") as handle:
        source_steps = parse_plan_text(handle.read())

    rewritten: List[Step] = []
    for step in source_steps:
        if len(step) < 3:
            return {
                "success": False,
                "steps": 0,
                "plan_content": "",
                "reason": f"unexpected source step: {step}",
            }
        edge = (step[1], step[2])
        action = edges.get(edge)
        if not action:
            return {
                "success": False,
                "steps": 0,
                "plan_content": "",
                "reason": f"source step uses an unknown edge: {step}",
            }
        rewritten.append([action] + list(step[1:]))

    valid, message = validate_plan(domain, problem, rewritten)
    if not valid:
        return {
            "success": False,
            "steps": len(rewritten),
            "plan_content": "",
            "reason": f"rewritten source plan is invalid: {message}",
        }
    if len(rewritten) != lower_bound:
        return {
            "success": False,
            "steps": len(rewritten),
            "plan_content": "",
            "reason": (
                f"rewritten source plan has {len(rewritten)} steps, lower "
                f"bound is {lower_bound}"
            ),
        }
    return {
        "success": True,
        "steps": len(rewritten),
        "plan_content": plan_text(rewritten),
        "reason": "rewritten source plan matches the lower bound",
    }

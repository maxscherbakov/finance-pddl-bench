"""Exact helpers for the two ``Cycles`` topologies.

Generic optimal planners (``seq-opt-lmcut`` / ``astar(cea())``) cannot prove
optimality for ``branches_20_cyclic_battery_low`` and
``branches_20_cyclic_loc_high`` in reasonable time: both have ~200 tasks and a
branching factor of ~20, while the admissible heuristics are far from the
optimum.

Both domains have a simple combinatorial lower bound:

* battery: ``execute_task`` consumes one charge level, ``recharge`` refills the
  battery.  With ``E`` remaining tasks and ``C`` executions per charge, at
  least ``E + ceil((E - C) / C)`` actions are needed.
* location: every ``execute_task`` requires being at the task's location.
  With ``L`` distinct goal locations and a start location inside ``L``, at
  least ``L - 1`` moves are needed.

If a valid plan matches the lower bound, it is optimal.  The source datasets
already contain such plans; the expander only adds preconditions / clone
actions, so it cannot lower the bound.  This module also rewrites a source
plan for the expanded domain (``execute_task`` -> ``execute_task_clone_k``
when the edge was converted to ``transition_mode``) and validates it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


FACT = Tuple[str, ...]
Atom = Tuple[str, FACT]


# ---------------------------------------------------------------------------
# PDDL AST helpers
# ---------------------------------------------------------------------------

def _sections(ast: Sequence[Any], name: str) -> List[Any]:
    return [
        item for item in ast
        if isinstance(item, list) and item and item[0] == name
    ]


def _section(ast: Sequence[Any], name: str) -> Optional[Any]:
    sections = _sections(ast, name)
    return sections[0] if sections else None


def _init_facts(problem_ast: Sequence[Any]) -> Set[FACT]:
    section = _section(problem_ast, ':init')
    if not section:
        return set()
    facts: Set[FACT] = set()
    for item in section[1:]:
        if isinstance(item, list) and item:
            facts.add(tuple(item))
    return facts


def _goal_atoms(problem_ast: Sequence[Any]) -> List[FACT]:
    section = _section(problem_ast, ':goal')
    if not section:
        return []
    return _flatten_and(section[1])


def _flatten_and(expr: Any) -> List[FACT]:
    if not isinstance(expr, list) or not expr:
        return []
    if expr[0] == 'and':
        out: List[FACT] = []
        for child in expr[1:]:
            out.extend(_flatten_and(child))
        return out
    return [tuple(expr)]


def _action_definitions(domain_ast: Sequence[Any]) -> Dict[str, Tuple[List[str], Any, Any]]:
    """Return ``name -> (parameter names, precondition, effect)``."""
    actions: Dict[str, Tuple[List[str], Any, Any]] = {}
    for section in _sections(domain_ast, ':action'):
        name = section[1]
        parameters: List[Any] = []
        precondition: Any = []
        effect: Any = []
        index = 2
        while index < len(section):
            key = section[index]
            if key == ':parameters':
                parameters = section[index + 1]
            elif key == ':precondition':
                precondition = section[index + 1]
            elif key == ':effect':
                effect = section[index + 1]
            index += 2

        names: List[str] = []
        index = 0
        while index < len(parameters):
            value = parameters[index]
            if isinstance(value, str) and value.startswith('?'):
                names.append(value)
                if index + 1 < len(parameters) and parameters[index + 1] == '-':
                    index += 2
            index += 1
        actions[name] = (names, precondition, effect)
    return actions


def _literals(expr: Any) -> List[Atom]:
    """Flatten a conjunction into ``('pos', atom)`` / ``('not', atom)``."""
    if not isinstance(expr, list) or not expr:
        return []
    if expr[0] == 'and':
        out: List[Atom] = []
        for child in expr[1:]:
            out.extend(_literals(child))
        return out
    if expr[0] == 'not':
        inner = _literals(expr[1])
        if len(inner) != 1 or inner[0][0] != 'pos':
            raise ValueError('unsupported negated expression')
        return [('not', inner[0][1])]
    if expr[0] in ('or', 'forall', 'exists', 'imply'):
        raise ValueError(f'unsupported expression: {expr[0]}')
    return [('pos', tuple(expr))]


def _ground(atom: Atom, binding: Dict[str, str]) -> Atom:
    kind, fact = atom
    return kind, tuple(binding.get(value, value) for value in fact)


def _holds(atom: Atom, state: Set[FACT]) -> bool:
    kind, fact = atom
    return fact in state if kind == 'pos' else fact not in state


def _apply(atom: Atom, state: Set[FACT]) -> None:
    kind, fact = atom
    if kind == 'pos':
        state.add(fact)
    else:
        state.discard(fact)


# ---------------------------------------------------------------------------
# Plan parsing / rewriting
# ---------------------------------------------------------------------------

def parse_plan_text(text: str) -> List[List[str]]:
    """Parse FD plan lines; comments and blank lines are ignored."""
    from pddl_parser import parse_pddl

    steps: List[List[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(';'):
            continue
        step = parse_pddl(line)
        if not isinstance(step, list) or not step:
            raise ValueError(f'cannot parse plan line: {line}')
        steps.append(list(step))
    return steps


def plan_text(steps: Sequence[Sequence[str]]) -> str:
    lines = [f'; cost = {len(steps)}']
    lines.extend('(' + ' '.join(step) + ')' for step in steps)
    return '\n'.join(lines) + '\n'


def transform_source_plan(
    steps: Sequence[Sequence[str]],
    problem_ast: Sequence[Any],
) -> List[List[str]]:
    """Replace ``execute_task`` with the clone action for converted edges."""
    transitions: Dict[Tuple[str, str], str] = {}
    for fact in _init_facts(problem_ast):
        if len(fact) == 4 and fact[0] == 'transition_mode':
            transitions[(fact[1], fact[2])] = fact[3]

    rewritten: List[List[str]] = []
    for step in steps:
        step = list(step)
        if (
            step
            and step[0] == 'execute_task'
            and len(step) >= 3
            and (step[1], step[2]) in transitions
        ):
            mode = transitions[(step[1], step[2])]
            suffix = mode.rsplit('_', 1)[-1]
            step[0] = f'execute_task_clone_{suffix}'
        rewritten.append(step)
    return rewritten


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_plan(
    domain_ast: Sequence[Any],
    problem_ast: Sequence[Any],
    steps: Sequence[Sequence[str]],
) -> Tuple[bool, str]:
    """Simulate a grounded STRIPS plan and check the goal."""
    actions = _action_definitions(domain_ast)
    state = set(_init_facts(problem_ast))

    for index, step in enumerate(steps, start=1):
        name = step[0]
        args = list(step[1:])
        if name not in actions:
            return False, f'step {index}: unknown action {name}'
        parameters, precondition, effect = actions[name]
        if len(parameters) != len(args):
            return False, (
                f'step {index}: {name} expects {len(parameters)} arguments, '
                f'got {len(args)}'
            )
        binding = dict(zip(parameters, args))
        try:
            preconditions = [
                _ground(atom, binding) for atom in _literals(precondition)
            ]
            effects = [_ground(atom, binding) for atom in _literals(effect)]
        except ValueError as exc:
            return False, f'step {index}: {exc}'
        if not all(_holds(atom, state) for atom in preconditions):
            return False, f'step {index}: precondition failed for {name}'
        for atom in effects:
            _apply(atom, state)

    for fact in _goal_atoms(problem_ast):
        if fact not in state:
            return False, f'goal not reached: {fact}'
    return True, 'ok'


# ---------------------------------------------------------------------------
# Lower bounds
# ---------------------------------------------------------------------------

def _required_execute_plan(
    problem_ast: Sequence[Any],
) -> Tuple[Optional[int], List[str]]:
    """Minimum execute actions and the tasks on disjoint shortest paths.

    BFS from all initially completed tasks.  For every goal task the shortest
    path length is a lower bound; the paths must be edge- and node-disjoint
    for the sum to be a valid lower bound (the 20 branches in the two cyclic
    topologies are independent, so this holds).  If the paths overlap, return
    ``(None, [])`` rather than an unsound bound.
    """
    from collections import deque

    init = _init_facts(problem_ast)
    completed = {
        fact[1] for fact in init
        if len(fact) >= 2 and fact[0] == 'task_completed'
    }
    goal_tasks = [
        fact[1] for fact in _goal_atoms(problem_ast)
        if len(fact) >= 2 and fact[0] == 'task_completed'
    ]
    if not goal_tasks:
        return 0, []

    adjacency: Dict[str, List[str]] = {}
    for fact in init:
        if len(fact) == 3 and fact[0] == 'next_task':
            adjacency.setdefault(fact[1], []).append(fact[2])
        elif len(fact) == 4 and fact[0] == 'transition_mode':
            adjacency.setdefault(fact[1], []).append(fact[2])

    distance = {task: 0 for task in completed}
    parent: Dict[str, str] = {}
    queue = deque(sorted(completed))
    while queue:
        current = queue.popleft()
        for successor in adjacency.get(current, ()):  # noqa: PLC0206
            if successor not in distance:
                distance[successor] = distance[current] + 1
                parent[successor] = current
                queue.append(successor)

    total = 0
    used_nodes: Set[str] = set()
    used_edges: Set[Tuple[str, str]] = set()
    used_starts: Set[str] = set()
    for goal in goal_tasks:
        if goal not in distance:
            return None, []
        if goal in completed:
            continue
        total += distance[goal]
        current = goal
        while current not in completed:
            predecessor = parent.get(current)
            if predecessor is None:
                return None, []
            edge = (predecessor, current)
            if edge in used_edges or current in used_nodes:
                return None, []
            used_edges.add(edge)
            used_nodes.add(current)
            current = predecessor
        if current in used_starts:
            return None, []
        used_starts.add(current)

    return total, sorted(used_nodes)


def _chain_length(start: str, edges: Dict[str, str]) -> int:
    seen: Set[str] = set()
    length = 0
    current = start
    while current in edges and current not in seen:
        seen.add(current)
        current = edges[current]
        length += 1
    return length


def battery_lower_bound(
    domain_ast: Sequence[Any],
    problem_ast: Sequence[Any],
) -> Optional[int]:
    """Lower bound for the battery topology, or ``None`` if not applicable."""
    init = _init_facts(problem_ast)
    executes, _ = _required_execute_plan(problem_ast)
    if executes is None:
        return None
    if executes == 0:
        return 0

    edges: Dict[str, str] = {}
    for fact in init:
        if len(fact) == 3 and fact[0] == 'next_level':
            edges[fact[1]] = fact[2]
    max_levels = [fact[1] for fact in init if len(fact) == 2 and fact[0] == 'max_level']
    current_levels = [
        fact[1] for fact in init if len(fact) == 2 and fact[0] == 'charge_level'
    ]
    if not edges or not max_levels or not current_levels:
        return None

    segment = _chain_length(max_levels[0], edges)
    initial = _chain_length(current_levels[0], edges)
    if segment <= 0:
        return None

    remaining = max(0, executes - initial)
    recharges = math.ceil(remaining / segment)
    return executes + recharges


def location_lower_bound(
    domain_ast: Sequence[Any],
    problem_ast: Sequence[Any],
) -> Optional[int]:
    """Lower bound for the location topology, or ``None`` if not applicable."""
    init = _init_facts(problem_ast)
    executes, tasks = _required_execute_plan(problem_ast)
    if executes is None:
        return None
    if executes == 0:
        return 0

    branch_at: Dict[str, str] = {}
    for fact in init:
        if len(fact) == 3 and fact[0] == 'branch_at':
            branch_at[fact[1]] = fact[2]
    starts = [fact[1] for fact in init if len(fact) == 2 and fact[0] == 'at']
    if not branch_at or not starts:
        return None

    locations = {branch_at[task] for task in tasks if task in branch_at}
    if not locations:
        return None
    moves = len(locations) - 1 if starts[0] in locations else len(locations)
    return executes + max(0, moves)


def lower_bound(
    domain_ast: Sequence[Any],
    problem_ast: Sequence[Any],
    kind: str,
) -> Optional[int]:
    if kind == 'battery':
        return battery_lower_bound(domain_ast, problem_ast)
    if kind == 'location':
        return location_lower_bound(domain_ast, problem_ast)
    raise ValueError(f'unknown cyclic topology kind: {kind}')


# ---------------------------------------------------------------------------
# Proven-optimal source fallback
# ---------------------------------------------------------------------------

def source_optimal_plan(
    input_folder: str,
    domain_ast: Sequence[Any],
    problem_ast: Sequence[Any],
    kind: str,
) -> Dict[str, Any]:
    """Return a proven-optimal plan derived from the source ``gold_plan.txt``.

    The result is ``{'success': bool, 'steps': int, 'plan_content': str,
    'lower_bound': int|None, 'reason': str}``.
    """
    import os

    source_plan = os.path.join(input_folder, 'gold_plan.txt')
    if not os.path.exists(source_plan):
        return {
            'success': False,
            'steps': 0,
            'plan_content': '',
            'lower_bound': None,
            'reason': 'source gold_plan.txt is missing',
        }

    bound = lower_bound(domain_ast, problem_ast, kind)
    if bound is None:
        return {
            'success': False,
            'steps': 0,
            'plan_content': '',
            'lower_bound': None,
            'reason': 'cannot compute a lower bound for this task',
        }

    with open(source_plan, 'r', encoding='utf-8') as handle:
        text = handle.read()
    try:
        steps = transform_source_plan(parse_plan_text(text), problem_ast)
    except ValueError as exc:
        return {
            'success': False,
            'steps': 0,
            'plan_content': '',
            'lower_bound': bound,
            'reason': f'cannot parse source plan: {exc}',
        }

    valid, message = validate_plan(domain_ast, problem_ast, steps)
    if not valid:
        return {
            'success': False,
            'steps': len(steps),
            'plan_content': '',
            'lower_bound': bound,
            'reason': f'source plan is invalid in the expanded task: {message}',
        }
    if len(steps) != bound:
        return {
            'success': False,
            'steps': len(steps),
            'plan_content': '',
            'lower_bound': bound,
            'reason': (
                f'source plan has {len(steps)} steps, lower bound is {bound}; '
                'optimality is not proven'
            ),
        }

    return {
        'success': True,
        'steps': len(steps),
        'plan_content': plan_text(steps),
        'lower_bound': bound,
        'reason': 'source plan matches the combinatorial lower bound',
    }

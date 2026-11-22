"""Evaluation utilities for plans produced by LLMs on the PDDL benchmark.

The module deliberately has **no network / LLM dependencies**.  It reuses the
project parser (:mod:`pddl_parser`) and implements a small ADL state simulator
that is sufficient for the generated finance/banking domains:

* ``:strips``, ``:typing`` and the ADL fragments used by the benchmark
  (``and`` / ``or`` / ``not`` / ``imply`` / ``forall`` / ``exists`` / ``when``);
* a proper type hierarchy (objects are visible through all supertypes, which
  matters for quantified preconditions such as ``forall (?x - workflow_step)``);
* actions with typed parameters and ``when`` / ``forall`` effects (the
  producer-consumer reset).

The public entry point is :class:`PDDLStateSimulatorAdvanced`; the module-level
helpers are also useful for notebooks and batch runners.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pddl_parser import parse_pddl

__all__ = [
    "PDDLStateSimulatorAdvanced",
    "PDDLPlanEvaluator",
    "extract_plan_actions",
    "parse_action_call",
    "evaluate_plan",
]

_NUMERIC_HEADS = {
    "increase",
    "decrease",
    "assign",
    "scale-up",
    "scale-down",
    "minimize",
    "maximize",
    "total-cost",
}

# A plan line such as ``1. (process_step a b)`` or ``- (process_step a b)``.
_PLAN_PREFIX_RE = re.compile(r"^\s*(?:(?:\d+[.):])|[-*+])?\s*")
_FLAT_ACTION_RE = re.compile(r"\([^()]*\)")


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def _items(ast: Any) -> List[Any]:
    """Return top-level items of a ``(define ...)`` tree."""
    if isinstance(ast, list) and ast and ast[0] == "define":
        return ast[1:]
    if isinstance(ast, list) and ast and isinstance(ast[0], list):
        return ast
    return []


def _section(ast: Any, name: str) -> Optional[List[Any]]:
    for item in _items(ast):
        if isinstance(item, list) and item and item[0] == name:
            return item
    return None


def _keyword_value(node: List[Any], keyword: str, default: Any = None) -> Any:
    for index, token in enumerate(node):
        if token == keyword and index + 1 < len(node):
            return node[index + 1]
    return default


def parse_typed_items(tokens: Sequence[Any]) -> List[Tuple[str, str]]:
    """Parse a PDDL typed list ``a b - t c - u`` preserving order.

    Repeated ``- type`` groups are supported.  Untyped trailing names default
    to ``object``.  Nested ``(either ...)`` types are flattened to the first
    alternative because the benchmark does not use them.
    """
    result: List[Tuple[str, str]] = []
    pending: List[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if isinstance(token, list):
            # A nested expression (e.g. ``(either t1 t2)``) is not expected in
            # a typed list.  Keep it out of the pending names.
            index += 1
            continue
        if token == "-":
            parent = tokens[index + 1] if index + 1 < len(tokens) else "object"
            if isinstance(parent, list):
                parent = parent[1] if len(parent) > 1 else "object"
            for name in pending:
                result.append((str(name), str(parent)))
            pending = []
            index += 2
        else:
            pending.append(str(token))
            index += 1
    for name in pending:
        result.append((name, "object"))
    return result


def _atom_key(node: Sequence[Any]) -> str:
    return "(" + " ".join(str(term) for term in node) + ")"


# ---------------------------------------------------------------------------
# Plan parsing
# ---------------------------------------------------------------------------

def parse_action_call(line: str) -> Optional[List[str]]:
    """Return ``[action, arg1, ...]`` for one plan line or ``None``.

    The function is intentionally tolerant to Markdown bullets, step numbers
    and trailing comments; it does **not** validate the action semantics.
    """
    if not isinstance(line, str):
        return None
    text = line.split(";", 1)[0].strip()
    if not text:
        return None
    text = _PLAN_PREFIX_RE.sub("", text)
    match = re.search(r"\(([^()]*)\)", text)
    if not match:
        return None
    tokens = match.group(1).split()
    return tokens or None


def extract_plan_actions(text: str) -> List[str]:
    """Extract ground action calls from an LLM answer.

    Supports plain plans, fenced code blocks, numbered/bulleted lines and
    several actions on one line.  Explanatory text without parentheses is
    ignored.  Unknown predicates are left in the result on purpose: the
    simulator will report them as an error instead of silently dropping them.
    """
    if not text:
        return []

    actions: List[str] = []
    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("```", "~~~", "#", ";")):
            continue
        # Drop a trailing PDDL comment, but keep the action itself.
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        line = _PLAN_PREFIX_RE.sub("", line)
        matches = _FLAT_ACTION_RE.findall(line)
        if matches:
            actions.extend(matches)

    if not actions:
        # Fallback for a one-line answer: ``(a x) (b x y)``.
        actions = _FLAT_ACTION_RE.findall(text)
    return actions


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class PDDLStateSimulatorAdvanced:
    """Small ADL simulator used to score a candidate plan.

    Parameters
    ----------
    domain_pddl, problem_pddl:
        Raw PDDL text (comments are stripped by :mod:`pddl_parser`).
    """

    def __init__(self, domain_pddl: str, problem_pddl: str):
        self.domain_ast = parse_pddl(domain_pddl)
        self.problem_ast = parse_pddl(problem_pddl)
        if not isinstance(self.domain_ast, list) or self.domain_ast[:1] != ["define"]:
            raise ValueError("domain.pddl is not a valid PDDL (define ...) document")
        if not isinstance(self.problem_ast, list) or self.problem_ast[:1] != ["define"]:
            raise ValueError("problem.pddl is not a valid PDDL (define ...) document")

        self.type_parents = self._extract_type_hierarchy()
        self.objects_by_type = self._extract_all_objects()
        self.all_objects = self._unique(self.objects_by_type.get("object", []))
        self.actions = self._extract_actions()
        self.initial_state = self._extract_state()
        self.goal = self._extract_goal()

    # -- generic helpers -------------------------------------------------

    @staticmethod
    def _unique(values: Iterable[str]) -> List[str]:
        seen: Set[str] = set()
        result: List[str] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(value)
        return result

    def _type_ancestors(self, type_name: str) -> List[str]:
        """Return ``type_name`` and all its supertypes, nearest first."""
        chain: List[str] = []
        seen: Set[str] = set()
        current: Optional[str] = str(type_name or "object")
        while current and current not in seen:
            seen.add(current)
            chain.append(current)
            current = self.type_parents.get(current)
        if "object" not in chain:
            chain.append("object")
        return chain

    def _objects_of_type(self, type_name: str) -> List[str]:
        if type_name in self.objects_by_type:
            return self.objects_by_type[type_name]
        # Unknown type: fall back to all objects rather than producing a
        # silently vacuous ``forall``.
        return self.all_objects

    # -- parsing ---------------------------------------------------------

    def _extract_type_hierarchy(self) -> Dict[str, Optional[str]]:
        parents: Dict[str, Optional[str]] = {"object": None}
        section = _section(self.domain_ast, ":types")
        if not section:
            return parents
        for name, parent in parse_typed_items(section[1:]):
            parents[name] = parent or "object"
        for name in list(parents):
            parent = parents[name]
            if parent and parent not in parents:
                parents[parent] = "object"
        return parents

    def _extract_all_objects(self) -> Dict[str, List[str]]:
        declared: List[Tuple[str, str]] = []
        for section_name, ast in ((":constants", self.domain_ast), (":objects", self.problem_ast)):
            section = _section(ast, section_name)
            if section:
                declared.extend(parse_typed_items(section[1:]))

        objects_by_type: Dict[str, List[str]] = {}
        for name, type_name in declared:
            for ancestor in self._type_ancestors(type_name):
                objects_by_type.setdefault(ancestor, []).append(name)
        objects_by_type["object"] = self._unique(objects_by_type.get("object", []))
        for type_name, names in list(objects_by_type.items()):
            objects_by_type[type_name] = self._unique(names)
        return objects_by_type

    def _extract_actions(self) -> Dict[str, Dict[str, Any]]:
        actions: Dict[str, Dict[str, Any]] = {}
        for item in _items(self.domain_ast):
            if not (isinstance(item, list) and item and item[0] == ":action"):
                continue
            name = str(item[1])
            parameters = _keyword_value(item, ":parameters", []) or []
            params: List[str] = []
            param_types: Dict[str, str] = {}
            for param_name, param_type in parse_typed_items(parameters):
                if param_name.startswith("?"):
                    params.append(param_name)
                    param_types[param_name] = param_type
            actions[name] = {
                "params": params,
                "param_types": param_types,
                "precondition": _keyword_value(item, ":precondition", []),
                "effect": _keyword_value(item, ":effect", []),
            }
        return actions

    def _extract_state(self) -> Set[str]:
        section = _section(self.problem_ast, ":init")
        state: Set[str] = set()
        if not section:
            return state

        def collect(node: Any) -> None:
            if not isinstance(node, list) or not node:
                return
            head = node[0]
            if head == "and":
                for child in node[1:]:
                    collect(child)
            elif head == "not":
                # Negated init facts are not part of the closed-world state.
                return
            elif head in _NUMERIC_HEADS or head == "=":
                return
            elif head in {"or", "imply", "forall", "exists", "when"}:
                # Not expected in :init; recurse only into the body if present.
                for child in node[1:]:
                    if isinstance(child, list):
                        collect(child)
            else:
                state.add(_atom_key(node))

        for item in section[1:]:
            collect(item)
        return state

    def _extract_goal(self) -> Any:
        section = _section(self.problem_ast, ":goal")
        if section and len(section) > 1:
            return section[1]
        return []

    # -- evaluation ------------------------------------------------------

    @staticmethod
    def _resolve_term(term: Any, binding: Dict[str, str]) -> Any:
        if isinstance(term, str) and term.startswith("?"):
            return binding.get(term, term)
        return term

    def _quantified_bindings(self, var_def: Any, binding: Dict[str, str]):
        variables = parse_typed_items(var_def if isinstance(var_def, list) else [])
        if not variables:
            yield dict(binding)
            return
        domains: List[List[Tuple[str, str]]] = []
        for var_name, var_type in variables:
            if not var_name.startswith("?"):
                continue
            objects = self._objects_of_type(var_type)
            domains.append([(var_name, obj) for obj in objects])
        if not domains:
            yield dict(binding)
            return
        for combination in itertools.product(*domains):
            new_binding = dict(binding)
            for var_name, obj in combination:
                new_binding[var_name] = obj
            yield new_binding

    def _evaluate(self, cond: Any, state: Set[str], binding: Dict[str, str]) -> bool:
        if cond is None:
            return True
        if isinstance(cond, str):
            # A bare symbol is not a valid condition; treat it as satisfied so
            # that malformed optional fields do not crash the evaluator.
            return True
        if not isinstance(cond, list) or not cond:
            return True

        head = cond[0]

        if head == "and":
            return all(self._evaluate(child, state, binding) for child in cond[1:])
        if head == "or":
            return any(self._evaluate(child, state, binding) for child in cond[1:])
        if head == "not":
            return not self._evaluate(cond[1], state, binding)
        if head in {"imply", "when"}:
            if len(cond) < 3:
                return True
            return (not self._evaluate(cond[1], state, binding)) or self._evaluate(
                cond[2], state, binding
            )
        if head == "forall":
            if len(cond) < 3:
                return True
            for new_binding in self._quantified_bindings(cond[1], binding):
                if not self._evaluate(cond[2], state, new_binding):
                    return False
            return True
        if head == "exists":
            if len(cond) < 3:
                return False
            for new_binding in self._quantified_bindings(cond[1], binding):
                if self._evaluate(cond[2], state, new_binding):
                    return True
            return False
        if head == "=":
            left = self._resolve_term(cond[1], binding) if len(cond) > 1 else None
            right = self._resolve_term(cond[2], binding) if len(cond) > 2 else None
            return left == right
        if head in _NUMERIC_HEADS:
            return True

        filled = [self._resolve_term(term, binding) for term in cond]
        return _atom_key(filled) in state

    def _ground_expression(self, expr: Any, binding: Dict[str, str]) -> str:
        """Render an expression with action parameters substituted."""
        if isinstance(expr, list):
            return "(" + " ".join(
                self._ground_expression(term, binding) if isinstance(term, list)
                else str(self._resolve_term(term, binding))
                for term in expr
            ) + ")"
        return str(expr)

    def _failing_preconditions(
        self, cond: Any, state: Set[str], binding: Dict[str, str]
    ):
        """Yield grounded preconditions that are false in ``state``.

        Only the top-level ``and`` is split into individual literals; a failed
        quantified or conditional sub-expression is reported as a whole.  This
        keeps the diagnostic readable without re-implementing a grounder.
        """
        if isinstance(cond, list) and cond and cond[0] == "and":
            for child in cond[1:]:
                yield from self._failing_preconditions(child, state, binding)
            return
        if isinstance(cond, list) and len(cond) >= 3 and cond[0] == "forall":
            for new_binding in self._quantified_bindings(cond[1], binding):
                if not self._evaluate(cond[2], state, new_binding):
                    yield from self._failing_preconditions(cond[2], state, new_binding)
                    return
            return
        if isinstance(cond, list) and len(cond) >= 3 and cond[0] == "imply":
            if self._evaluate(cond[1], state, binding) and not self._evaluate(
                cond[2], state, binding
            ):
                yield from self._failing_preconditions(cond[2], state, binding)
            return
        if not self._evaluate(cond, state, binding):
            yield self._ground_expression(cond, binding)

    def _apply_effects_recursive(
        self, effect: Any, state: Set[str], binding: Dict[str, str]
    ) -> None:
        if not isinstance(effect, list) or not effect:
            return
        head = effect[0]

        if head == "and":
            for child in effect[1:]:
                self._apply_effects_recursive(child, state, binding)
            return
        if head == "when":
            if len(effect) >= 3 and self._evaluate(effect[1], state, binding):
                self._apply_effects_recursive(effect[2], state, binding)
            return
        if head == "forall":
            if len(effect) < 3:
                return
            for new_binding in self._quantified_bindings(effect[1], binding):
                self._apply_effects_recursive(effect[2], state, new_binding)
            return
        if head == "not":
            if len(effect) < 2 or not isinstance(effect[1], list):
                return
            filled = [self._resolve_term(term, binding) for term in effect[1]]
            state.discard(_atom_key(filled))
            return
        if head in _NUMERIC_HEADS or head == "=":
            return

        filled = [self._resolve_term(term, binding) for term in effect]
        state.add(_atom_key(filled))

    # -- public API ------------------------------------------------------

    def calculate_metrics(self, plan: Any, gold_plan_len: int) -> Dict[str, Any]:
        """Simulate ``plan`` and return quality metrics.

        Parameters
        ----------
        plan:
            Either raw LLM text or a pre-parsed list of action lines.
        gold_plan_len:
            Length of the reference (gold) plan.

        Returns
        -------
        dict with the historical keys ``Executability``, ``Completeness``,
        ``Optimality``, ``PlanLength``, ``ValidSteps`` and ``Error`` plus
        explicit helper fields used by the reporting notebook.  When a step
        fails, ``FailedAtStep``/``FailedAction`` identify it and
        ``FailedPreconditions`` lists the grounded precondition literals that
        were false in the current state.
        """
        if isinstance(plan, str):
            actions = extract_plan_actions(plan)
        elif isinstance(plan, (list, tuple)):
            actions = []
            for item in plan:
                if isinstance(item, str):
                    parsed = parse_action_call(item)
                    if parsed:
                        actions.append("(" + " ".join(parsed) + ")")
                elif isinstance(item, (list, tuple)) and item:
                    actions.append("(" + " ".join(str(term) for term in item) + ")")
        else:
            actions = []

        total = len(actions)
        state = set(self.initial_state)
        valid_steps = 0
        error: Optional[str] = None
        failed_at: Optional[int] = None
        failed_action: Optional[str] = None
        failed_preconditions: List[str] = []

        if total == 0:
            error = "Empty plan"

        for index, action_line in enumerate(actions, start=1):
            parsed = parse_action_call(action_line)
            if not parsed:
                error = f"Could not parse action at step {index}: {action_line!r}"
                failed_at = index
                failed_action = action_line
                break

            action_name, args = parsed[0], parsed[1:]
            if action_name not in self.actions:
                error = f"Unknown action at step {index}: {action_name}"
                failed_at = index
                failed_action = action_line
                break

            schema = self.actions[action_name]
            expected = schema["params"]
            if len(args) != len(expected):
                error = (
                    f"Arg count mismatch for {action_name} at step {index}: "
                    f"expected {len(expected)}, got {len(args)}"
                )
                failed_at = index
                failed_action = action_line
                break

            binding = dict(zip(expected, args))
            if not self._evaluate(schema["precondition"], state, binding):
                error = f"Precondition failed for {action_name} at step {index}"
                failed_at = index
                failed_action = action_line
                failed_preconditions = list(
                    self._failing_preconditions(schema["precondition"], state, binding)
                )
                break

            self._apply_effects_recursive(schema["effect"], state, binding)
            valid_steps = index

        goal_reached = bool(self._evaluate(self.goal, state, {}))
        complete = bool(total > 0 and valid_steps == total and goal_reached)
        if total > 0 and valid_steps == total and not goal_reached and error is None:
            error = "Goal not reached"

        executability = valid_steps / total if total else 0.0
        completeness = 1.0 if complete else 0.0
        if complete and gold_plan_len > 0:
            # 1.0 means "as short as the reference"; a longer valid plan is
            # penalised, a shorter one is capped at 1.0 (the reference is the
            # gold optimum for the instance).
            optimality = min(1.0, gold_plan_len / total)
        else:
            optimality = 0.0

        return {
            "Executability": executability,
            "Completeness": completeness,
            "Optimality": optimality,
            "PlanLength": total,
            "ValidSteps": valid_steps,
            "GoalReached": goal_reached,
            "GoldPlanLength": int(gold_plan_len or 0),
            "LengthRatio": (total / gold_plan_len) if gold_plan_len else 0.0,
            "FailedAtStep": failed_at,
            "FailedAction": failed_action,
            "FailedPreconditions": failed_preconditions,
            "Error": error,
        }


# Historical alias used by earlier notebooks.
PDDLPlanEvaluator = PDDLStateSimulatorAdvanced


def evaluate_plan(
    domain_pddl: str,
    problem_pddl: str,
    plan: Any,
    gold_plan_len: int,
) -> Dict[str, Any]:
    """Convenience one-shot wrapper around :class:`PDDLStateSimulatorAdvanced`."""
    simulator = PDDLStateSimulatorAdvanced(domain_pddl, problem_pddl)
    return simulator.calculate_metrics(plan, gold_plan_len)

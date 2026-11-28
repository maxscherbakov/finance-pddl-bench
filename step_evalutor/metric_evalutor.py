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

In addition to the strict prefix metrics (``Executability`` /
``Completeness`` / ``Optimality``), :meth:`PDDLStateSimulatorAdvanced.
calculate_metrics` computes *forced* counterparts.  A step whose precondition
fails is classified into a category with a critical/non-critical severity; a
non-critical failure (wrong action variant, wrong mode/channel, static
requirement) is counted as executed and its declared effects are applied, so
the run can continue.  Critical failures still abort the forced run.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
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

_LOGICAL_HEADS = {"and", "or", "not", "imply", "when", "forall", "exists"}


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FailedAtom:
    """One grounded precondition literal that is false in the current state."""

    predicate: str
    args: Tuple[str, ...]
    ground: str
    negated: bool = False


@dataclass
class StepResult:
    """Outcome of one plan step in either the strict or the forced run."""

    index: int
    action: str
    status: str  # "ok" | "forced" | "failed"
    category: Optional[str] = None
    severity: Optional[str] = None
    failed_preconditions: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "step": self.index,
            "action": self.action,
            "status": self.status,
            "category": self.category,
            "severity": self.severity,
            "failed_preconditions": list(self.failed_preconditions),
        }


@dataclass
class RunResult:
    """Full trace of one sequential execution of a plan."""

    steps: List[StepResult]
    state: Set[str]
    ok_steps: int
    forced_steps: int
    error: Optional[str]
    error_category: Optional[str]
    error_severity: Optional[str]
    failed_at: Optional[int] = None
    failed_action: Optional[str] = None
    failed_preconditions: List[str] = field(default_factory=list)
    error_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def valid_steps(self) -> int:
        return self.ok_steps + self.forced_steps

    def trace(self) -> List[Dict[str, Any]]:
        return [step.as_dict() for step in self.steps]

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
        self.constants = self._extract_constants()
        self.objects_direct_by_type = self._extract_direct_declarations()
        self.constant_only_types = self._extract_constant_only_types()
        self.predicates = self._extract_predicates()
        self.actions = self._extract_actions()
        self.effect_predicates = self._extract_effect_predicates()
        self.action_effect_groups, self.action_effect_group_key = (
            self._build_action_effect_groups()
        )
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

    def _extract_constants(self) -> Set[str]:
        """Names declared in the domain ``:constants`` section."""
        section = _section(self.domain_ast, ":constants")
        if not section:
            return set()
        return {name for name, _ in parse_typed_items(section[1:])}

    def _extract_direct_declarations(self) -> Dict[str, List[str]]:
        """Objects/constants grouped by their *declared* (not inherited) type."""
        declared: List[Tuple[str, str]] = []
        for section_name, ast in (
            (":constants", self.domain_ast),
            (":objects", self.problem_ast),
        ):
            section = _section(ast, section_name)
            if section:
                declared.extend(parse_typed_items(section[1:]))
        direct: Dict[str, List[str]] = {}
        for name, type_name in declared:
            direct.setdefault(type_name, []).append(name)
        return {type_name: self._unique(names) for type_name, names in direct.items()}

    def _extract_constant_only_types(self) -> Set[str]:
        """Types whose every declared instance is a domain constant.

        The benchmark uses such types for mode/channel/phase identifiers.  A
        mismatching argument of one of these types is a routing/configuration
        mistake, not a wrong workflow step.
        """
        result: Set[str] = set()
        for type_name, names in self.objects_direct_by_type.items():
            if names and all(name in self.constants for name in names):
                result.add(type_name)
        return result

    def _extract_predicates(self) -> Dict[str, Tuple[str, ...]]:
        """Parse ``:predicates`` into ``{name: (param_type, ...)}``."""
        section = _section(self.domain_ast, ":predicates")
        result: Dict[str, Tuple[str, ...]] = {}
        if not section:
            return result
        for item in section[1:]:
            if not (isinstance(item, list) and item):
                continue
            name = str(item[0])
            result[name] = tuple(
                param_type for _, param_type in parse_typed_items(item[1:])
            )
        return result

    def _extract_effect_predicates(self) -> Set[str]:
        """Predicates that can be added or removed by some action effect."""
        result: Set[str] = set()

        def walk_effect(node: Any) -> None:
            if not isinstance(node, list) or not node:
                return
            head = node[0]
            if head == "and":
                for child in node[1:]:
                    walk_effect(child)
                return
            if head in {"not", "or", "imply"}:
                for child in node[1:]:
                    if isinstance(child, list):
                        walk_effect(child)
                return
            if head == "forall":
                if len(node) >= 3:
                    walk_effect(node[2])
                return
            if head == "when":
                # Only the effect body changes the state; the condition does not.
                if len(node) >= 3:
                    walk_effect(node[2])
                return
            if head in _NUMERIC_HEADS or head == "=":
                return
            result.add(str(head))

        for schema in self.actions.values():
            walk_effect(schema["effect"])
        return result

    def _canonical_effect(self, expr: Any, params: Sequence[str]) -> Any:
        """Alpha-rename action parameters so effects can be compared structurally."""
        if isinstance(expr, list):
            return tuple(self._canonical_effect(term, params) for term in expr)
        if isinstance(expr, str) and expr.startswith("?"):
            try:
                return f"${list(params).index(expr)}"
            except ValueError:
                return expr
        return expr

    def _build_action_effect_groups(
        self,
    ) -> Tuple[Dict[Any, List[str]], Dict[str, Any]]:
        """Group actions with the same parameter types and the same effect.

        The benchmark's base action and its ``*_clone_k`` variants land in one
        group: they differ only in the routing literal, not in what they do.
        """
        groups: Dict[Any, List[str]] = {}
        action_key: Dict[str, Any] = {}
        for name, schema in self.actions.items():
            key = (
                tuple(schema["param_types"].get(p, "object") for p in schema["params"]),
                self._canonical_effect(schema["effect"], schema["params"]),
            )
            groups.setdefault(key, []).append(name)
            action_key[name] = key
        return groups, action_key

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

    def _failing_precondition_atoms(
        self,
        cond: Any,
        state: Set[str],
        binding: Dict[str, str],
        negated: bool = False,
    ):
        """Yield structured grounded literals that are false in ``state``.

        The top-level ``and``, ``forall`` and ``imply`` are split into the
        individual literals that actually failed.  Negative literals are
        unwrapped so that the caller can look at their predicate and arguments
        without special-casing ``not``.
        """
        if isinstance(cond, list) and cond and cond[0] == "and":
            for child in cond[1:]:
                yield from self._failing_precondition_atoms(
                    child, state, binding, negated
                )
            return
        if isinstance(cond, list) and len(cond) >= 3 and cond[0] == "forall":
            for new_binding in self._quantified_bindings(cond[1], binding):
                if not self._evaluate(cond[2], state, new_binding):
                    yield from self._failing_precondition_atoms(
                        cond[2], state, new_binding, negated
                    )
                    return
            return
        if isinstance(cond, list) and len(cond) >= 3 and cond[0] == "imply":
            if self._evaluate(cond[1], state, binding) and not self._evaluate(
                cond[2], state, binding
            ):
                yield from self._failing_precondition_atoms(
                    cond[2], state, binding, negated
                )
            return

        if self._evaluate(cond, state, binding):
            return

        ground = self._ground_expression(cond, binding)
        if isinstance(cond, list) and cond and cond[0] == "not":
            inner = cond[1] if len(cond) > 1 else None
            if (
                isinstance(inner, list)
                and inner
                and inner[0] not in _LOGICAL_HEADS
                and inner[0] not in _NUMERIC_HEADS
                and inner[0] != "="
            ):
                filled = [self._resolve_term(term, binding) for term in inner]
                yield FailedAtom(
                    predicate=str(filled[0]),
                    args=tuple(str(term) for term in filled[1:]),
                    ground=ground,
                    negated=not negated,
                )
                return
        if (
            isinstance(cond, list)
            and cond
            and cond[0] not in _LOGICAL_HEADS
            and cond[0] not in _NUMERIC_HEADS
            and cond[0] != "="
        ):
            filled = [self._resolve_term(term, binding) for term in cond]
            yield FailedAtom(
                predicate=str(filled[0]),
                args=tuple(str(term) for term in filled[1:]),
                ground=ground,
                negated=negated,
            )
            return
        yield FailedAtom(predicate="", args=(), ground=ground, negated=negated)

    def _failing_preconditions(
        self, cond: Any, state: Set[str], binding: Dict[str, str]
    ) -> List[str]:
        """Yield grounded preconditions that are false in ``state``."""
        return [
            atom.ground
            for atom in self._failing_precondition_atoms(cond, state, binding)
        ]

    # -- error classification -------------------------------------------

    def _normalize_metadata(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Turn a ``mapping.json``-like payload into classification hints.

        The function accepts either the raw mapping produced by the semantic
        mapper (abstract name -> semantic name) or a small explicit dict with
        ``transition_predicates`` / ``requirement_predicates`` /
        ``completion_predicates`` / ``clone_groups``.  Both directions of a
        mapping are understood, so the evaluator works on abstract and themed
        domains alike.
        """
        config: Dict[str, Any] = {
            "transition_predicates": set(),
            "requirement_predicates": set(),
            "completion_predicates": set(),
            "clone_groups": {},
            "action_to_clone_group": {},
        }
        if not metadata:
            return config

        for key in (
            "transition_predicates",
            "requirement_predicates",
            "completion_predicates",
        ):
            values = metadata.get(key)
            if values:
                config[key].update(str(value) for value in values)

        explicit_groups = metadata.get("clone_groups") or {}
        if isinstance(explicit_groups, dict):
            for group, members in explicit_groups.items():
                members = {str(member) for member in members}
                config["clone_groups"][str(group)] = members

        predicates = metadata.get("predicates") or {}
        if isinstance(predicates, dict):
            for source, target in predicates.items():
                source, target = str(source), str(target)
                available = (
                    target
                    if target in self.predicates or target in self.effect_predicates
                    else source
                    if source in self.predicates or source in self.effect_predicates
                    else None
                )
                if available is None:
                    continue
                abstract = source.lower()
                if "transition" in abstract or abstract in {"next_task", "next_step"}:
                    config["transition_predicates"].add(available)
                if abstract.startswith("ext_pred_"):
                    config["requirement_predicates"].add(available)
                if "completed" in abstract:
                    config["completion_predicates"].add(available)

        actions = metadata.get("actions") or {}
        if isinstance(actions, dict):
            grouped: Dict[str, Set[str]] = {}
            for source, target in actions.items():
                source, target = str(source), str(target)
                available = (
                    target
                    if target in self.actions
                    else source
                    if source in self.actions
                    else None
                )
                if available is None:
                    continue
                if "_clone_" in source:
                    base = source.split("_clone_", 1)[0]
                else:
                    base = source
                grouped.setdefault(base, set()).add(available)
            for group, members in grouped.items():
                if len(members) > 1:
                    config["clone_groups"][group] = members

        for group, members in config["clone_groups"].items():
            for member in members:
                config["action_to_clone_group"][member] = members
        return config

    def _is_static_predicate(self, predicate: str) -> bool:
        return bool(predicate) and predicate not in self.effect_predicates

    def _predicate_signature(self, predicate: str) -> Optional[Tuple[str, ...]]:
        return self.predicates.get(predicate)

    @staticmethod
    def _parse_state_atom(key: str) -> Optional[Tuple[str, Tuple[str, ...]]]:
        text = key.strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1]
        parts = text.split()
        if not parts:
            return None
        return parts[0], tuple(parts[1:])

    def _state_atoms(self, state: Set[str]) -> List[Tuple[str, Tuple[str, ...]]]:
        atoms = []
        for key in state:
            parsed = self._parse_state_atom(key)
            if parsed is not None:
                atoms.append(parsed)
        return atoms

    def _type_at(self, predicate: str, index: int) -> Optional[str]:
        signature = self._predicate_signature(predicate)
        if signature is None or index >= len(signature):
            return None
        return signature[index]

    def _position_is_mode_like(
        self, predicate: str, index: int, value: str, config: Dict[str, Any]
    ) -> bool:
        """A differing argument is a mode/phase identifier, not a workflow step."""
        declared_type = self._type_at(predicate, index)
        if declared_type is not None:
            return declared_type in self.constant_only_types
        return value in self.constants

    def _atom_requirement_like(
        self,
        atom: FailedAtom,
        config: Dict[str, Any],
    ) -> bool:
        """A unary static literal acts as a configuration/requirement flag."""
        if not atom.predicate:
            return False
        if atom.predicate in config["requirement_predicates"]:
            return True
        if atom.predicate in config["transition_predicates"]:
            return False
        if not self._is_static_predicate(atom.predicate):
            return False
        return len(atom.args) <= 1

    def _atom_has_near_miss(
        self,
        atom: FailedAtom,
        state_atoms: Sequence[Tuple[str, Tuple[str, ...]]],
        config: Dict[str, Any],
    ) -> Optional[str]:
        """Return a category if a sibling/mode fact explains the failure."""
        if (
            not atom.predicate
            or atom.negated
            or not self._is_static_predicate(atom.predicate)
        ):
            return None
        arity = len(atom.args)
        for predicate, args in state_atoms:
            if not self._is_static_predicate(predicate):
                continue
            if predicate == atom.predicate and len(args) == arity:
                diff = [
                    index
                    for index, (left, right) in enumerate(zip(args, atom.args))
                    if left != right
                ]
                if len(diff) == 1 and self._position_is_mode_like(
                    atom.predicate, diff[0], args[diff[0]], config
                ):
                    return "mode_argument_mismatch"
                continue
            # ``next_task(p, n)`` vs ``transition_mode(p, n, mode_k)`` and
            # the reverse: one predicate is a prefix/extension of the other.
            if len(args) == arity + 1 and tuple(args[:arity]) == atom.args:
                if self._prefix_types_match(predicate, atom.predicate, arity):
                    return "mode_variant_mismatch"
            if arity == len(args) + 1 and tuple(atom.args[: len(args)]) == args:
                if self._prefix_types_match(atom.predicate, predicate, len(args)):
                    return "mode_variant_mismatch"
        return None

    def _prefix_types_match(
        self, longer_predicate: str, shorter_predicate: str, length: int
    ) -> bool:
        longer = self._predicate_signature(longer_predicate)
        shorter = self._predicate_signature(shorter_predicate)
        if longer is None or shorter is None or len(shorter) != length:
            return True
        return tuple(longer[:length]) == tuple(shorter)

    def _sibling_actions(self, action_name: str, config: Dict[str, Any]) -> List[str]:
        group = config["action_to_clone_group"].get(action_name)
        if group:
            return sorted(name for name in group if name != action_name)
        key = self.action_effect_group_key.get(action_name)
        if key is None:
            return []
        # An empty effect says nothing about the intended transition, so such
        # actions are never treated as interchangeable variants.
        if not key[1]:
            return []
        return [
            name for name in self.action_effect_groups.get(key, []) if name != action_name
        ]

    def _find_applicable_sibling(
        self,
        action_name: str,
        args: Sequence[str],
        state: Set[str],
        config: Dict[str, Any],
    ) -> Optional[str]:
        """Find an equivalent-effect action that *is* applicable with these args.

        This is the precise signal for ``base action where a clone was needed``:
        the model picked the right step and objects, only the action wrapper
        (mode/channel variant) was wrong.
        """
        for sibling in self._sibling_actions(action_name, config):
            schema = self.actions[sibling]
            if len(schema["params"]) != len(args):
                continue
            binding = dict(zip(schema["params"], args))
            if self._evaluate(schema["precondition"], state, binding):
                return sibling
        return None

    def _classify_precondition_failure(
        self,
        action_name: str,
        args: Sequence[str],
        state: Set[str],
        atoms: Sequence[FailedAtom],
        config: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Return ``(category, severity)`` for a failed precondition.

        Defaults follow the agreed policy:

        * a step that is only a wrong action variant / mode is non-critical;
        * static configuration requirements are non-critical;
        * any failed dynamic precondition (ordering, predecessor, stage) is
          critical;
        * an unexplained transition atom is critical.
        """
        if self._find_applicable_sibling(action_name, args, state, config):
            return "mode_variant_mismatch", "non_critical"

        if any(
            atom.predicate and not self._is_static_predicate(atom.predicate)
            for atom in atoms
        ):
            return "ordering_violation", "critical"

        static_atoms = [atom for atom in atoms if atom.predicate]
        if static_atoms and all(
            self._atom_requirement_like(atom, config) for atom in static_atoms
        ):
            return "static_requirement_missing", "non_critical"

        state_atoms = self._state_atoms(state)
        for atom in static_atoms:
            near = self._atom_has_near_miss(atom, state_atoms, config)
            if near is not None:
                return near, "non_critical"

        return "invalid_transition", "critical"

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

    @staticmethod
    def _coerce_actions(plan: Any) -> List[str]:
        """Normalise raw LLM text / action lists to ``"(action arg1 ...)"`` lines."""
        if isinstance(plan, str):
            return extract_plan_actions(plan)
        if isinstance(plan, (list, tuple)):
            actions: List[str] = []
            for item in plan:
                if isinstance(item, str):
                    parsed = parse_action_call(item)
                    if parsed:
                        actions.append("(" + " ".join(parsed) + ")")
                elif isinstance(item, (list, tuple)) and item:
                    actions.append("(" + " ".join(str(term) for term in item) + ")")
            return actions
        return []

    def _structural_failure(
        self,
        parsed: Optional[List[str]],
        action_line: str,
        index: int,
        validate_arguments: bool,
    ) -> Optional[Tuple[str, str, str]]:
        """Return ``(category, severity, message)`` or ``None`` for a well-formed step."""
        if not parsed:
            return (
                "parse_error",
                "critical",
                f"Could not parse action at step {index}: {action_line!r}",
            )

        action_name, args = parsed[0], parsed[1:]
        if action_name not in self.actions:
            return (
                "unknown_action",
                "critical",
                f"Unknown action at step {index}: {action_name}",
            )

        schema = self.actions[action_name]
        expected = schema["params"]
        if len(args) != len(expected):
            return (
                "arg_count_mismatch",
                "critical",
                (
                    f"Arg count mismatch for {action_name} at step {index}: "
                    f"expected {len(expected)}, got {len(args)}"
                ),
            )

        if validate_arguments:
            unknown = [arg for arg in args if arg not in self.all_objects]
            if unknown:
                return (
                    "unknown_object",
                    "critical",
                    (
                        f"Unknown object(s) {unknown} in {action_name} "
                        f"at step {index}"
                    ),
                )
            for param, arg in zip(expected, args):
                expected_type = schema["param_types"].get(param, "object")
                if arg not in self._objects_of_type(expected_type):
                    return (
                        "type_mismatch",
                        "critical",
                        (
                            f"Type mismatch for {action_name} at step {index}: "
                            f"{arg} is not a {expected_type}"
                        ),
                    )
        return None

    def _run_plan(
        self,
        actions: Sequence[str],
        *,
        force: bool,
        validate_arguments: bool,
        metadata: Optional[Dict[str, Any]],
    ) -> RunResult:
        """Execute ``actions`` once, optionally forcing non-critical failures."""
        total = len(actions)
        state = set(self.initial_state)
        steps: List[StepResult] = []
        error_counts: Dict[str, int] = {}
        config = self._normalize_metadata(metadata)

        if total == 0:
            return RunResult(
                steps=steps,
                state=state,
                ok_steps=0,
                forced_steps=0,
                error="Empty plan",
                error_category="empty_plan",
                error_severity="critical",
                error_counts=error_counts,
            )

        ok_steps = 0
        forced_steps = 0
        error: Optional[str] = None
        error_category: Optional[str] = None
        error_severity: Optional[str] = None
        failed_at: Optional[int] = None
        failed_action: Optional[str] = None
        failed_preconditions: List[str] = []

        for index, action_line in enumerate(actions, start=1):
            parsed = parse_action_call(action_line)
            structural = self._structural_failure(
                parsed, action_line, index, validate_arguments
            )
            if structural is not None:
                category, severity, message = structural
                steps.append(
                    StepResult(index, action_line, "failed", category, severity)
                )
                error_counts[category] = error_counts.get(category, 0) + 1
                error = message
                error_category = category
                error_severity = severity
                failed_at = index
                failed_action = action_line
                break

            assert parsed is not None
            action_name, args = parsed[0], parsed[1:]
            schema = self.actions[action_name]
            binding = dict(zip(schema["params"], args))

            if self._evaluate(schema["precondition"], state, binding):
                self._apply_effects_recursive(schema["effect"], state, binding)
                ok_steps += 1
                steps.append(StepResult(index, action_line, "ok"))
                continue

            atoms = list(
                self._failing_precondition_atoms(
                    schema["precondition"], state, binding
                )
            )
            step_preconditions = [atom.ground for atom in atoms]
            category, severity = self._classify_precondition_failure(
                action_name, args, state, atoms, config
            )
            critical = severity == "critical"
            error_counts[category] = error_counts.get(category, 0) + 1

            if force and not critical:
                steps.append(
                    StepResult(
                        index,
                        action_line,
                        "forced",
                        category,
                        severity,
                        step_preconditions,
                    )
                )
                # Forced continuation: assume the step's declared effects hold.
                self._apply_effects_recursive(schema["effect"], state, binding)
                forced_steps += 1
                continue

            steps.append(
                StepResult(
                    index,
                    action_line,
                    "failed",
                    category,
                    severity,
                    step_preconditions,
                )
            )
            error = f"Precondition failed for {action_name} at step {index}"
            error_category = category
            error_severity = severity
            failed_at = index
            failed_action = action_line
            failed_preconditions = step_preconditions
            break

        return RunResult(
            steps=steps,
            state=state,
            ok_steps=ok_steps,
            forced_steps=forced_steps,
            error=error,
            error_category=error_category,
            error_severity=error_severity,
            failed_at=failed_at,
            failed_action=failed_action,
            failed_preconditions=failed_preconditions,
            error_counts=error_counts,
        )

    def calculate_metrics(
        self,
        plan: Any,
        gold_plan_len: int,
        *,
        validate_arguments: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Simulate ``plan`` and return strict and forced quality metrics.

        Parameters
        ----------
        plan:
            Either raw LLM text or a pre-parsed list of action lines.
        gold_plan_len:
            Length of the reference (gold) plan.
        validate_arguments:
            When true, the evaluator additionally rejects steps whose
            arguments are not declared objects/constants or do not match the
            action's parameter types.  Disabled by default to keep the
            historical behaviour unchanged.
        metadata:
            Optional ``mapping.json``-like payload or an explicit dict with
            ``transition_predicates`` / ``requirement_predicates`` /
            ``completion_predicates`` / ``clone_groups``.  Only refines error
            classification; structural heuristics are used without it.

        Returns
        -------
        dict with the historical keys ``Executability``, ``Completeness``,
        ``Optimality``, ``PlanLength``, ``ValidSteps`` and ``Error`` plus the
        forced counterparts ``ForcedExecutability``, ``ForcedCompleteness``
        and ``ForcedOptimality``.  ``ForcedSteps``/``ForcedErrorCounts``/
        ``ForcedStepTrace`` describe which steps had to be forced and why.
        """
        actions = self._coerce_actions(plan)
        total = len(actions)
        gold = int(gold_plan_len or 0)

        strict = self._run_plan(
            actions,
            force=False,
            validate_arguments=validate_arguments,
            metadata=metadata,
        )
        forced = self._run_plan(
            actions,
            force=True,
            validate_arguments=validate_arguments,
            metadata=metadata,
        )

        goal_reached = bool(self._evaluate(self.goal, strict.state, {}))
        forced_goal_reached = bool(self._evaluate(self.goal, forced.state, {}))

        complete = bool(
            total > 0 and strict.valid_steps == total and goal_reached
        )
        if total > 0 and strict.valid_steps == total and not goal_reached and strict.error is None:
            strict.error = "Goal not reached"

        forced_complete = bool(
            total > 0 and forced.valid_steps == total and forced_goal_reached
        )
        if (
            total > 0
            and forced.valid_steps == total
            and not forced_goal_reached
            and forced.error is None
        ):
            forced.error = "Goal not reached"

        executability = strict.valid_steps / total if total else 0.0
        completeness = 1.0 if complete else 0.0
        if complete and gold > 0:
            # 1.0 means "as short as the reference"; a longer valid plan is
            # penalised, a shorter one is capped at 1.0 (the reference is the
            # gold optimum for the instance).
            optimality = min(1.0, gold / total)
        else:
            optimality = 0.0

        forced_executability = forced.valid_steps / total if total else 0.0
        forced_completeness = 1.0 if forced_complete else 0.0
        if forced_complete and gold > 0:
            # Forced steps are deliberately not penalised: the plan is treated
            # as "almost ordinary", with the error count reported separately.
            forced_optimality = min(1.0, gold / total)
        else:
            forced_optimality = 0.0

        return {
            "Executability": executability,
            "Completeness": completeness,
            "Optimality": optimality,
            "PlanLength": total,
            "ValidSteps": strict.valid_steps,
            "GoalReached": goal_reached,
            "GoldPlanLength": gold,
            "LengthRatio": (total / gold) if gold else 0.0,
            "FailedAtStep": strict.failed_at,
            "FailedAction": strict.failed_action,
            "FailedPreconditions": strict.failed_preconditions,
            "Error": strict.error,
            "FailedErrorCategory": strict.error_category,
            "FailedErrorSeverity": strict.error_severity,
            "StepTrace": strict.trace(),
            # -- forced metrics -------------------------------------------------
            "ForcedExecutability": forced_executability,
            "ForcedCompleteness": forced_completeness,
            "ForcedOptimality": forced_optimality,
            "ForcedValidSteps": forced.valid_steps,
            "ForcedSteps": forced.forced_steps,
            "ForcedGoalReached": forced_goal_reached,
            "ForcedFailedAtStep": forced.failed_at,
            "ForcedFailedAction": forced.failed_action,
            "ForcedFailedPreconditions": forced.failed_preconditions,
            "ForcedError": forced.error,
            "ForcedErrorCategory": forced.error_category,
            "ForcedErrorSeverity": forced.error_severity,
            "ForcedErrorCounts": dict(forced.error_counts),
            "ForcedStepTrace": forced.trace(),
        }


# Historical alias used by earlier notebooks.
PDDLPlanEvaluator = PDDLStateSimulatorAdvanced


def evaluate_plan(
    domain_pddl: str,
    problem_pddl: str,
    plan: Any,
    gold_plan_len: int,
    *,
    validate_arguments: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience one-shot wrapper around :class:`PDDLStateSimulatorAdvanced`."""
    simulator = PDDLStateSimulatorAdvanced(domain_pddl, problem_pddl)
    return simulator.calculate_metrics(
        plan,
        gold_plan_len,
        validate_arguments=validate_arguments,
        metadata=metadata,
    )

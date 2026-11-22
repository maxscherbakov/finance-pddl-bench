"""Static semantic grounding for the PDDL benchmark.

The mapper is a **rename-only** post-processing stage.  It never creates or
removes logical structure: given the same input files it produces byte-for-byte
the same output, with every abstract benchmark name replaced by a curated
finance/banking term.

Public entry points
-------------------
``extract_profile``       -- deterministic AST profile of a domain/problem pair
``build_mapping``         -- pure function, profile + vocabulary pack -> mapping
``apply_mapping``         -- category-aware rename of both ASTs
``rename_plan``           -- rename an existing gold plan (no replanning)
``SemanticMapper``        -- backwards-compatible OO wrapper
``apply_semantics_and_replan`` -- ground one already-expanded folder
``run``                   -- batch-ground a tree of expanded instances

No LLM, no network, no randomness.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pddl_parser import parse_pddl, unparse_pddl


# ==========================================
# 0. Constants and errors
# ==========================================

DEFAULT_PACK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "packs",
    "finance_banking_v1.json",
)

MAX_NAME_LEN = 92
NAME_RE = re.compile(r"^[a-z_][a-z0-9_]*$")

RESERVED_WORDS = {
    "and", "or", "not", "imply", "forall", "exists", "when", "either",
    "object", "number", "define", "domain", "problem", "requirements",
    "types", "constants", "predicates", "functions", "action", "parameters",
    "precondition", "effect", "init", "goal", "metric", "total-cost",
}

REQUIRED_PACK_SECTIONS = (
    "pack_id",
    "version",
    "base_types",
    "base_predicates",
    "generated_predicates",
    "base_actions",
    "base_action_patterns",
    "base_constants",
    "stage_names",
    "stage_aliases",
    "segment_lexicon",
    "case_step_verbs",
    "type_taxonomy",
    "requirement_predicates",
    "background_predicates",
    "handler_channel_pairs",
    "case_profiles",
    "worker_roles",
    "capacity_tiers",
    "branch_offices",
    "alternative_markers",
    "disambiguators",
    "variable_names",
    "naming",
    "lint",
    "source_patterns",
)

NAMING_KEYS = (
    "open_step",
    "close_step",
    "step_bare_template",
    "branch_template",
    "department_template",
    "worker_template",
    "main_template",
    "fallback_template",
)

SOURCE_PATTERN_KEYS = (
    "ext_type",
    "ext_pred",
    "mode",
    "phase_branch_task",
    "department_stage_token",
    "worker_step",
    "main_step",
    "level",
    "location",
    "clone",
    "step_token",
)

LINT_KEYS = (
    "predicate_prefixes",
    "action_prefixes",
    "type_suffixes",
    "leak_patterns",
)

class SemanticMapperError(RuntimeError):
    """Base class for semantic mapping failures."""


class PackError(SemanticMapperError):
    """Vocabulary pack is missing a section or is malformed."""


class UnmappedSymbolsError(SemanticMapperError):
    """At least one abstract symbol survived the rename."""


class UnmappedPlanActionError(SemanticMapperError):
    """A plan action has no entry in the action mapping."""


class UnmappedPlanObjectError(SemanticMapperError):
    """A plan argument has no entry in the object/constant mapping."""


# ==========================================
# 1. Profile structures
# ==========================================

@dataclass
class TypedItem:
    name: str
    type: str


@dataclass
class PredicateDef:
    name: str
    args: List[TypedItem] = field(default_factory=list)


@dataclass
class ActionDef:
    name: str
    params: List[TypedItem] = field(default_factory=list)
    precondition: Any = None
    effect: Any = None


@dataclass
class SemanticProfile:
    domain_name: str = ""
    problem_name: str = ""
    types: Dict[str, str] = field(default_factory=dict)
    constants: Dict[str, str] = field(default_factory=dict)
    objects: Dict[str, str] = field(default_factory=dict)
    predicates: Dict[str, PredicateDef] = field(default_factory=dict)
    actions: Dict[str, ActionDef] = field(default_factory=dict)
    init_facts: List[Any] = field(default_factory=list)
    goal_ast: Any = None
    variables: List[str] = field(default_factory=list)


@dataclass
class Mapping:
    domain: Dict[str, str] = field(default_factory=dict)
    problem: Dict[str, str] = field(default_factory=dict)
    types: Dict[str, str] = field(default_factory=dict)
    predicates: Dict[str, str] = field(default_factory=dict)
    actions: Dict[str, str] = field(default_factory=dict)
    constants: Dict[str, str] = field(default_factory=dict)
    objects: Dict[str, str] = field(default_factory=dict)
    variables: Dict[str, str] = field(default_factory=dict)
    predicate_registers: Dict[str, str] = field(default_factory=dict)
    fallbacks: List[Dict[str, str]] = field(default_factory=list)
    pack_id: str = ""
    pack_version: str = ""

    def to_dict(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "pack_id": self.pack_id,
            "pack_version": self.pack_version,
        }
        if instance_id is not None:
            result["instance_id"] = instance_id
        result.update({
            "domain": dict(self.domain),
            "problem": dict(self.problem),
            "types": dict(self.types),
            "predicates": dict(self.predicates),
            "actions": dict(self.actions),
            "constants": dict(self.constants),
            "objects": dict(self.objects),
            "variables": dict(self.variables),
            "predicate_registers": dict(self.predicate_registers),
            "fallbacks": list(self.fallbacks),
        })
        return result


# ==========================================
# 2. Typed-list utilities
# ==========================================

def parse_typed_items(tokens: Sequence[str]) -> List[TypedItem]:
    """Parse a PDDL typed list ``a b - t c d - u`` preserving order."""
    items: List[TypedItem] = []
    pending: List[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "-":
            parent = tokens[i + 1] if i + 1 < len(tokens) else "object"
            for name in pending:
                items.append(TypedItem(name, parent))
            pending = []
            i += 2
        else:
            pending.append(token)
            i += 1
    for name in pending:
        items.append(TypedItem(name, "object"))
    return items


def build_typed_tokens(items: Iterable[TypedItem]) -> List[str]:
    """Inverse of :func:`parse_typed_items`, grouping consecutive types."""
    tokens: List[str] = []
    group: List[str] = []
    current_type: Optional[str] = None
    for item in items:
        if current_type is None:
            current_type = item.type
        if item.type != current_type:
            tokens.extend(group)
            tokens.extend(["-", current_type])
            group = []
            current_type = item.type
        group.append(item.name)
    if group:
        tokens.extend(group)
        tokens.extend(["-", current_type if current_type is not None else "object"])
    return tokens


# ==========================================
# 3. Pack loading and validation
# ==========================================

def load_pack(pack_path: Optional[str] = None) -> Dict[str, Any]:
    path = pack_path or DEFAULT_PACK_PATH
    try:
        with open(path, "r", encoding="utf-8") as handle:
            pack = json.load(handle)
    except (OSError, ValueError) as exc:
        raise PackError(f"cannot load pack {path!r}: {exc}") from exc

    missing = [section for section in REQUIRED_PACK_SECTIONS if section not in pack]
    if missing:
        raise PackError(f"pack {path!r} is missing sections: {', '.join(missing)}")
    return pack


def validate_pack(pack: Dict[str, Any]) -> List[str]:
    """Return a list of schema/volume errors (empty means valid)."""
    errors: List[str] = []
    for section in REQUIRED_PACK_SECTIONS:
        if section not in pack:
            errors.append(f"missing section: {section}")

    if errors:
        return errors

    def require_list(name: str, minimum: int = 1) -> None:
        value = pack.get(name)
        if not isinstance(value, list) or len(value) < minimum:
            errors.append(f"{name}: expected a list with at least {minimum} items")

    require_list("stage_names", 1)
    require_list("requirement_predicates", 20)
    require_list("background_predicates", 20)
    require_list("handler_channel_pairs", 20)
    require_list("base_action_patterns", 1)

    if not isinstance(pack.get("base_types"), dict) or not pack["base_types"]:
        errors.append("base_types: expected a non-empty object")
    if not isinstance(pack.get("base_predicates"), dict) or not pack["base_predicates"]:
        errors.append("base_predicates: expected a non-empty object")
    if not isinstance(pack.get("base_actions"), dict) or not pack["base_actions"]:
        errors.append("base_actions: expected a non-empty object")
    if not isinstance(pack.get("variable_names"), dict):
        errors.append("variable_names: expected an object")

    verbs = pack.get("case_step_verbs", {})
    if not isinstance(verbs, dict):
        errors.append("case_step_verbs: expected an object")
    else:
        for stage in pack.get("stage_names", []):
            if len(verbs.get(stage, [])) < 40:
                errors.append(f"case_step_verbs[{stage!r}]: expected at least 40 verbs")
        if len(verbs.get("generic", [])) < 40:
            errors.append("case_step_verbs['generic']: expected at least 40 verbs")

    taxonomy = pack.get("type_taxonomy", {})
    if not isinstance(taxonomy, dict):
        errors.append("type_taxonomy: expected an object")
    else:
        for depth, names in taxonomy.items():
            if not isinstance(names, list) or not names:
                errors.append(f"type_taxonomy[{depth!r}]: expected a non-empty list")
    if len(taxonomy.get("0", [])) < 1 or len(taxonomy.get("1", [])) < 2 \
            or len(taxonomy.get("2", [])) < 4:
        errors.append("type_taxonomy: expected at least 1/2/4 names for depths 0/1/2")

    for index, pair in enumerate(pack.get("handler_channel_pairs", [])):
        if not isinstance(pair, list) or len(pair) != 2:
            errors.append(f"handler_channel_pairs[{index}]: expected [handler, channel]")

    require_list("worker_roles", 1)
    require_list("alternative_markers", 1)
    require_list("disambiguators", 1)
    require_list("capacity_tiers", 1)
    require_list("branch_offices", 1)

    profiles = pack.get("case_profiles")
    if not isinstance(profiles, dict):
        errors.append("case_profiles: expected an object")
    else:
        capacity = 1
        for key in ("business_lines", "service_channels"):
            values = profiles.get(key)
            if not isinstance(values, list) or not values or not all(
                isinstance(item, str) and item for item in values
            ):
                errors.append(f"case_profiles[{key!r}]: expected a non-empty list of words")
            else:
                capacity *= len(values)
        if capacity < 1024:
            errors.append(
                "case_profiles: expected at least 1024 business-line/channel combinations"
            )

    naming = pack.get("naming")
    if not isinstance(naming, dict):
        errors.append("naming: expected an object")
    else:
        for key in NAMING_KEYS:
            if not isinstance(naming.get(key), str) or not naming[key]:
                errors.append(f"naming[{key!r}]: expected a non-empty string")
            elif any(placeholder in naming[key]
                     for placeholder in ("{branch}", "{step}", "{number}", "{depth}")):
                errors.append(
                    f"naming[{key!r}]: structural indices are not allowed in names"
                )

    lint = pack.get("lint")
    if not isinstance(lint, dict):
        errors.append("lint: expected an object")
    else:
        for key in LINT_KEYS:
            value = lint.get(key)
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                errors.append(f"lint[{key!r}]: expected a list of strings")

    patterns = pack.get("source_patterns")
    if not isinstance(patterns, dict):
        errors.append("source_patterns: expected an object")
    else:
        for key in SOURCE_PATTERN_KEYS:
            value = patterns.get(key)
            if not isinstance(value, str) or not value:
                errors.append(f"source_patterns[{key!r}]: expected a non-empty string")
                continue
            try:
                re.compile(value)
            except re.error as exc:
                errors.append(f"source_patterns[{key!r}]: invalid regex ({exc})")

    return errors


# ==========================================
# 4. AST helpers
# ==========================================

def _section(ast: Any, name: str) -> Optional[List[Any]]:
    if not isinstance(ast, list):
        return None
    for item in ast[1:]:
        if isinstance(item, list) and item and item[0] == name:
            return item
    return None


def _walk_lists(ast: Any) -> Iterable[List[Any]]:
    if isinstance(ast, list):
        yield ast
        for item in ast:
            yield from _walk_lists(item)


def _collect_variables(ast: Any) -> List[str]:
    seen = set()
    ordered: List[str] = []

    def visit(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, str) and node.startswith("?"):
            if node not in seen:
                seen.add(node)
                ordered.append(node)

    visit(ast)
    return ordered


def _args_of(action_ast: List[Any]) -> List[Any]:
    if ":parameters" in action_ast:
        value = action_ast[action_ast.index(":parameters") + 1]
        return value if isinstance(value, list) else []
    return []


def _effect_of(action_ast: List[Any]) -> Any:
    if ":effect" in action_ast:
        return action_ast[action_ast.index(":effect") + 1]
    return None


def _precondition_of(action_ast: List[Any]) -> Any:
    if ":precondition" in action_ast:
        return action_ast[action_ast.index(":precondition") + 1]
    return None


# ==========================================
# 5. Profile extraction
# ==========================================

def extract_profile(domain_ast: Any, problem_ast: Any) -> SemanticProfile:
    """Build a deterministic, order-preserving profile of both PDDL files."""
    if not (isinstance(domain_ast, list) and domain_ast and domain_ast[0] == "define"):
        raise SemanticMapperError("domain AST is not a (define ...) form")
    if not (isinstance(problem_ast, list) and problem_ast and problem_ast[0] == "define"):
        raise SemanticMapperError("problem AST is not a (define ...) form")

    profile = SemanticProfile()

    dom_header = next(
        (x for x in domain_ast[1:] if isinstance(x, list) and x and x[0] == "domain"),
        None,
    )
    prob_header = next(
        (x for x in problem_ast[1:] if isinstance(x, list) and x and x[0] == "problem"),
        None,
    )
    profile.domain_name = dom_header[1] if dom_header and len(dom_header) > 1 else ""
    profile.problem_name = prob_header[1] if prob_header and len(prob_header) > 1 else ""

    types_sec = _section(domain_ast, ":types")
    if types_sec:
        for item in parse_typed_items(types_sec[1:]):
            profile.types[item.name] = item.type

    const_sec = _section(domain_ast, ":constants")
    if const_sec:
        for item in parse_typed_items(const_sec[1:]):
            profile.constants[item.name] = item.type

    obj_sec = _section(problem_ast, ":objects")
    if obj_sec:
        for item in parse_typed_items(obj_sec[1:]):
            profile.objects[item.name] = item.type

    pred_sec = _section(domain_ast, ":predicates")
    if pred_sec:
        for raw in pred_sec[1:]:
            if not isinstance(raw, list) or not raw:
                continue
            name = raw[0]
            args = parse_typed_items(raw[1:]) if len(raw) > 1 else []
            profile.predicates[name] = PredicateDef(name=name, args=args)

    for item in domain_ast[1:]:
        if not (isinstance(item, list) and item and item[0] == ":action"):
            continue
        if len(item) < 2:
            continue
        name = item[1]
        profile.actions[name] = ActionDef(
            name=name,
            params=parse_typed_items(_args_of(item)),
            precondition=_precondition_of(item),
            effect=_effect_of(item),
        )

    init_sec = _section(problem_ast, ":init")
    if init_sec:
        profile.init_facts = list(init_sec[1:])

    profile.goal_ast = _section(problem_ast, ":goal")
    if profile.goal_ast is not None and len(profile.goal_ast) > 1:
        profile.goal_ast = profile.goal_ast[1]

    profile.variables = _collect_variables(domain_ast)
    return profile


# ==========================================
# 6. Name helpers
# ==========================================

def _sanitize(name: str) -> str:
    value = (name or "").strip().lower()
    value = re.sub(r"[^a-z0-9_]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    if not value:
        value = "unnamed"
    if value[0].isdigit():
        value = "x_" + value
    return value


def _fit(name: str, max_len: int = MAX_NAME_LEN) -> str:
    """Shorten an over-long name while keeping its first and most specific tokens.

    Semantic names are ``<stage>_<case profile>_<verb>``; the stage is the first
    token and the verb is the tail.  Dropping middle qualifier words preserves
    more meaning than dropping the leading ones.
    """
    if len(name) <= max_len:
        return name

    parts = name.split("_")
    head = parts[0]
    tail: List[str] = []
    for part in reversed(parts[1:]):
        candidate = "_".join([head] + [part] + tail)
        if len(candidate) > max_len:
            break
        tail.insert(0, part)
    shortened = "_".join([head] + tail)
    if shortened:
        return shortened[:max_len].rstrip("_")
    return name[:max_len].rstrip("_")


def _append_suffix(base: str, suffix: str, max_len: int = MAX_NAME_LEN) -> str:
    room = max_len - len(suffix)
    stem = base[:room].rstrip("_") if room > 0 else ""
    return (stem + suffix).strip("_")


def _word_index(index: int, words: Sequence[str]) -> str:
    """Encode a zero-based counter as a deterministic sequence of words.

    ``0 -> words[0]``, ``1 -> words[1]``, ..., ``len(words) -> words[0] +
    words[0]``.  The encoding is bijective, so two different counters never
    produce the same phrase even after the base vocabulary is exhausted.
    """
    if not words:
        return "variant"
    result: List[str] = []
    value = index + 1
    while value > 0:
        value, remainder = divmod(value - 1, len(words))
        result.append(words[remainder])
    return "_".join(result)


class _NameAllocator:
    """Allocates unique names inside a category and across categories."""

    def __init__(self, disambiguators: Optional[Sequence[str]] = None) -> None:
        self.by_category: Dict[str, set] = {}
        self.all_used: set = set()
        self.disambiguators = list(disambiguators or [])

    def _conflict(self, category: str, name: str) -> bool:
        return (
            name in self.by_category.get(category, set())
            or name in self.all_used
            or name in RESERVED_WORDS
        )

    def take(self, category: str, candidate: str) -> str:
        base = _sanitize(_fit(_sanitize(candidate)))
        name = base
        index = 0
        while self._conflict(category, name):
            suffix = "_" + _word_index(index, self.disambiguators)
            name = _append_suffix(base, suffix)
            index += 1
        self.by_category.setdefault(category, set()).add(name)
        self.all_used.add(name)
        return name

    def take_variable(self, candidate: str) -> str:
        bare = candidate[1:] if candidate.startswith("?") else candidate
        base = _fit(_sanitize(bare))
        name = "?" + base
        index = 0
        while self._conflict("variables", name):
            suffix = "_" + _word_index(index, self.disambiguators)
            name = "?" + _append_suffix(base, suffix)
            index += 1
        self.by_category.setdefault("variables", set()).add(name)
        self.all_used.add(name)
        return name


# ==========================================
# 7. Vocabulary mapping
# ==========================================

def _naming(pack: Dict[str, Any]) -> Dict[str, str]:
    naming = pack.get("naming")
    if not isinstance(naming, dict):
        raise PackError("pack is missing the 'naming' section")
    return naming


def _source_patterns(pack: Dict[str, Any]) -> Dict[str, str]:
    patterns = pack.get("source_patterns")
    if not isinstance(patterns, dict):
        raise PackError("pack is missing the 'source_patterns' section")
    return patterns


def _type_depth(name: str, types: Dict[str, str], ext_type_pattern: str) -> int:
    depth = 0
    current = name
    seen = set()
    while current in types and current not in seen:
        seen.add(current)
        parent = types[current]
        if not re.match(ext_type_pattern, parent):
            break
        depth += 1
        current = parent
    return depth


def _stage_verbs(pack: Dict[str, Any], stage: str) -> List[str]:
    verbs = pack["case_step_verbs"].get(stage) or pack["case_step_verbs"].get("generic") or []
    return verbs


def _alt_depth(name: str) -> int:
    """Number of trailing underscores (0 for canonical symbols).

    Alternative / detour / dead-end nodes added by the upstream datasets keep
    the canonical name with one or more trailing underscores
    (``phase_1_branch_1_task_2_``).  The depth identifies the alternative.
    """
    return len(name) - len(name.rstrip("_"))


def _natural_key(name: str) -> tuple:
    """Sort key where numeric segments compare numerically (2 < 10)."""
    parts = re.split(r"(\d+)", name)
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part) for part in parts
    )


def _ordered_symbols(names: Iterable[str]) -> List[str]:
    """Stable, presentation-order independent allocation order."""
    return sorted(names, key=_natural_key)


def _ordered_objects(names: Iterable[str]) -> List[str]:
    """Canonical objects before their alternatives, then by natural name.

    This keeps the clean semantic name on the canonical node no matter how the
    source ``:objects`` section is ordered (the ``*_shuffled`` datasets permute
    it), and gives alternatives a deterministic ``alt`` marker instead.
    """
    return sorted(names, key=lambda name: (_alt_depth(name), _natural_key(name)))


def stage_verb(pack: Dict[str, Any], stage: str, number: int) -> str:
    """Business verb for the ``number``-th step of a stage (1-based)."""
    verbs = _stage_verbs(pack, stage)
    if not verbs:
        return _naming(pack).get("step_bare_template", "process_step")
    return verbs[(number - 1) % len(verbs)]


def case_qualifier(pack: Dict[str, Any], branch: int) -> str:
    """Semantic case profile for a branch, without structural indices.

    The profile is a deterministic combination of a business line and a
    service channel from the pack.  With 32 x 32 entries this covers 1024
    parallel branches; the alternative markers extend the range further.
    """
    profiles = pack.get("case_profiles") or {}
    lines = list(profiles.get("business_lines") or ["retail"])
    channels = list(profiles.get("service_channels") or ["branch"])
    markers = list(pack.get("alternative_markers") or ["variant"])
    value = abs(int(branch)) - 1
    parts = [
        lines[value % len(lines)],
        channels[(value // len(lines)) % len(channels)],
    ]
    higher = value // (len(lines) * len(channels))
    if higher:
        parts.append(_word_index(higher - 1, markers))
    return "_".join(parts)


def _alternative_marker(pack: Dict[str, Any], depth: int) -> str:
    markers = list(pack.get("alternative_markers") or ["variant"])
    return _word_index(depth - 1, markers)


def _step_label(
    pack: Dict[str, Any],
    stage: str,
    token: str,
    patterns: Optional[Dict[str, str]] = None,
    depth: int = 0,
) -> str:
    naming = _naming(pack)
    patterns = patterns or _source_patterns(pack)
    if token == "start":
        label = naming["open_step"]
    elif token == "end":
        label = naming["close_step"]
    else:
        match = re.match(patterns["step_token"], token)
        if not match:
            label = _sanitize(token)
        else:
            number = int(match.group(1))
            label = naming["open_step"] if number == 0 \
                else stage_verb(pack, stage, number)
    if depth:
        label = f"{label}_{_alternative_marker(pack, depth)}"
    return label


def _domain_target(domain_name: str, pack: Dict[str, Any]) -> str:
    for key, value in (pack.get("domain_names") or {}).items():
        if domain_name == key or domain_name.startswith(key + "-") \
                or domain_name.startswith(key + "_"):
            return value
    base = _sanitize(domain_name)
    return base if base not in RESERVED_WORDS else pack.get("default_domain_name", "workflow")


def _problem_target(pack: Dict[str, Any]) -> str:
    return pack.get("default_problem_name", "workflow_bundle")


def _map_instance_symbol(
    name: str,
    pack: Dict[str, Any],
    is_constant: bool,
) -> Optional[str]:
    """Return a semantic candidate or ``None`` if L5 fallback is required."""
    naming = _naming(pack)
    patterns = _source_patterns(pack)
    base = name.rstrip("_")
    depth = _alt_depth(name)

    if base in pack.get("base_constants", {}):
        return pack["base_constants"][base]

    mode_match = re.match(patterns["mode"], base)
    if mode_match:
        pairs = pack["handler_channel_pairs"]
        if pairs:
            return pairs[int(mode_match.group(1)) % len(pairs)][1]

    family_a = re.match(patterns["phase_branch_task"], base)
    if family_a:
        stage_index = int(family_a.group(1)) - 1
        stage_names = pack["stage_names"]
        if 0 <= stage_index < len(stage_names):
            stage = stage_names[stage_index]
        else:
            stage = stage_names[-1]
        branch = int(family_a.group(2))
        label = _step_label(pack, stage, family_a.group(3), patterns, depth)
        return naming["branch_template"].format(
            stage=stage, case=case_qualifier(pack, branch), label=label
        )

    family_b = re.match(patterns["department_stage_token"], base)
    if family_b:
        dept_raw = family_b.group(1)
        dept = pack["segment_lexicon"].get(dept_raw, dept_raw)
        stage = pack["stage_aliases"].get(family_b.group(2), family_b.group(2))
        label = _step_label(pack, stage, family_b.group(3), patterns, depth)
        return naming["department_template"].format(
            department=dept, stage=stage, label=label
        )

    worker = re.match(patterns["worker_step"], base)
    if worker:
        roles = list(pack.get("worker_roles") or ["case_officer"])
        role = roles[(int(worker.group(1)) - 1) % len(roles)]
        number = int(worker.group(2))
        label = naming["open_step"] if number == 0 \
            else stage_verb(pack, "generic", number)
        if depth:
            label = f"{label}_{_alternative_marker(pack, depth)}"
        return naming["worker_template"].format(worker=role, label=label)

    main = re.match(patterns["main_step"], base)
    if main:
        number = int(main.group(1))
        label = naming["open_step"] if number == 0 \
            else stage_verb(pack, "generic", number)
        if depth:
            label = f"{label}_{_alternative_marker(pack, depth)}"
        return naming["main_template"].format(label=label)

    level = re.match(patterns["level"], base)
    if level:
        tiers = list(pack.get("capacity_tiers") or [])
        if tiers:
            tier = tiers[int(level.group(1)) % len(tiers)]
            return f"capacity_tier_{tier}"

    location = re.match(patterns["location"], base)
    if location:
        offices = list(pack.get("branch_offices") or [])
        if offices:
            office = offices[(int(location.group(1)) - 1) % len(offices)]
            return f"branch_office_{office}"

    return _segment_translate(base, pack)


def _segment_translate(base: str, pack: Dict[str, Any]) -> Optional[str]:
    lexicon = pack.get("segment_lexicon", {})
    parts = [part for part in base.split("_") if part]
    translated = False
    result: List[str] = []
    for part in parts:
        if part in lexicon:
            result.append(lexicon[part])
            translated = True
        else:
            result.append(part)
    if not translated:
        return None
    return "_".join(result)


def _detect_registers(
    profile: SemanticProfile, ext_pred_pattern: str
) -> Dict[str, str]:
    used_in_precondition = set()
    for action in profile.actions.values():
        for node in _walk_lists(action.precondition):
            if node and isinstance(node[0], str) and node[0] in profile.predicates:
                used_in_precondition.add(node[0])
    registers = {}
    for name in profile.predicates:
        if re.match(ext_pred_pattern, name):
            registers[name] = "requirement" if name in used_in_precondition else "background"
    return registers


def _fallback(
    category: str,
    source: str,
    counter: int,
    template: str,
    disambiguators: Sequence[str] = (),
) -> Tuple[str, Dict[str, str]]:
    marker = _word_index(counter - 1, list(disambiguators) or ["variant"])
    assigned = template.format(category=category, marker=marker)
    warning = {
        "category": category,
        "source": source,
        "assigned": assigned,
        "reason": "l5_fallback",
    }
    return assigned, warning


# ==========================================
# 8. build_mapping
# ==========================================

def build_mapping(profile: SemanticProfile, pack: Dict[str, Any]) -> Mapping:
    """Pure, deterministic profile -> mapping function."""
    mapping = Mapping(pack_id=pack.get("pack_id", ""), pack_version=pack.get("version", ""))
    naming = _naming(pack)
    patterns = _source_patterns(pack)
    disambiguators = list(pack.get("disambiguators") or [])
    alloc = _NameAllocator(disambiguators)
    fallback_counters: Dict[str, int] = {}

    def fallback_name(category: str, source: str) -> str:
        counter = fallback_counters.get(category, 0) + 1
        fallback_counters[category] = counter
        assigned, warning = _fallback(
            category, source, counter, naming["fallback_template"],
            disambiguators,
        )
        mapping.fallbacks.append(warning)
        return alloc.take(category, assigned)

    # L0: domain / problem names
    if profile.domain_name:
        mapping.domain[profile.domain_name] = alloc.take(
            "domain", _domain_target(profile.domain_name, pack)
        )
    if profile.problem_name:
        mapping.problem[profile.problem_name] = alloc.take(
            "problem", _problem_target(pack)
        )

    # L1: types
    ext_type_counters: Dict[int, int] = {}
    for name in _ordered_symbols(profile.types):
        if name in pack["base_types"]:
            candidate = pack["base_types"][name]
        elif re.match(patterns["ext_type"], name):
            depth = _type_depth(name, profile.types, patterns["ext_type"])
            taxonomies = pack.get("type_taxonomy", {})
            pool = taxonomies.get(str(depth))
            if not pool:
                deepest = max((int(k) for k in taxonomies), default=0)
                base_pool = taxonomies.get(str(deepest)) or ["regulated_step"]
                pool = [f"{base_pool[0]}_specialized"]
            index = ext_type_counters.get(depth, 0)
            ext_type_counters[depth] = index + 1
            candidate = pool[index % len(pool)]
            if index >= len(pool):
                cycle = index // len(pool)
                candidate = f"{candidate}_specialized"
                if cycle > 1:
                    candidate = f"{candidate}_{cycle}"
        else:
            candidate = _segment_translate(name, pack) or fallback_name("type", name)
        mapping.types[name] = alloc.take("types", candidate)

    # L2: predicates
    registers = _detect_registers(profile, patterns["ext_pred"])
    mapping.predicate_registers = registers
    register_counters = {"requirement": 0, "background": 0}
    for name in _ordered_symbols(profile.predicates):
        if name in pack["base_predicates"]:
            candidate = pack["base_predicates"][name]
        elif name in pack["generated_predicates"]:
            candidate = pack["generated_predicates"][name]
        elif re.match(patterns["ext_pred"], name):
            register = registers.get(name, "background")
            pool = pack["requirement_predicates"] if register == "requirement" \
                else pack["background_predicates"]
            index = register_counters[register]
            register_counters[register] = index + 1
            if not pool:
                candidate = fallback_name("predicate", name)
            else:
                candidate = pool[index % len(pool)]
                if index >= len(pool):
                    cycle = index // len(pool)
                    suffix = chr(ord("b") + cycle - 1) if cycle <= 25 else f"b{cycle}"
                    candidate = f"{candidate}_{suffix}"
        else:
            candidate = _segment_translate(name, pack) or fallback_name("predicate", name)
        mapping.predicates[name] = alloc.take("predicates", candidate)

    # L3: actions
    pairs = pack["handler_channel_pairs"]
    for name in _ordered_symbols(profile.actions):
        if name in pack["base_actions"]:
            candidate = pack["base_actions"][name]
        else:
            clone = re.match(patterns["clone"], name)
            if clone and pairs:
                index = int(clone.group(2))
                candidate = pairs[index % len(pairs)][0]
            else:
                candidate = None
                for rule in pack["base_action_patterns"]:
                    match = re.match(rule["pattern"], name)
                    if not match:
                        continue
                    groups = match.groups()
                    target = groups[-1] if groups else ""
                    if target.isdigit():
                        idx = int(target) - 1
                        stage_names = pack["stage_names"]
                        if 0 <= idx < len(stage_names):
                            target = stage_names[idx]
                    else:
                        target = pack["stage_aliases"].get(target, target)
                    candidate = rule["template"].replace("{stage_1}", target)
                    break
                if candidate is None:
                    candidate = _segment_translate(name, pack) \
                        or fallback_name("action", name)
        mapping.actions[name] = alloc.take("actions", candidate)

    # L4: constants, then objects
    for name in _ordered_symbols(profile.constants):
        candidate = _map_instance_symbol(name, pack, is_constant=True)
        if candidate is None:
            candidate = fallback_name("constant", name)
        mapping.constants[name] = alloc.take("constants", candidate)

    for name in _ordered_objects(profile.objects):
        candidate = _map_instance_symbol(name, pack, is_constant=False)
        if candidate is None:
            candidate = fallback_name("object", name)
        mapping.objects[name] = alloc.take("objects", candidate)

    # L5: variables (by name, globally consistent)
    for variable in _ordered_symbols(profile.variables):
        bare = variable[1:] if variable.startswith("?") else variable
        candidate = pack["variable_names"].get(bare)
        if candidate is None:
            candidate = f"var_{_sanitize(bare)}"
        mapping.variables[variable] = alloc.take_variable(candidate)

    return mapping


# ==========================================
# 9. apply_mapping
# ==========================================

def _token_table(mapping: Mapping) -> Dict[str, str]:
    table: Dict[str, str] = {}
    for category in (
        mapping.domain,
        mapping.problem,
        mapping.types,
        mapping.predicates,
        mapping.actions,
        mapping.constants,
        mapping.objects,
        mapping.variables,
    ):
        table.update(category)
    return table


def _rename_ast(node: Any, table: Dict[str, str]) -> Any:
    if isinstance(node, list):
        return [_rename_ast(item, table) for item in node]
    if isinstance(node, str):
        return table.get(node, node)
    return node


def _source_symbols(mapping: Mapping) -> set:
    symbols = set()
    for category in (
        mapping.domain,
        mapping.problem,
        mapping.types,
        mapping.predicates,
        mapping.actions,
        mapping.constants,
        mapping.objects,
        mapping.variables,
    ):
        symbols.update(category.keys())
    return symbols


def _collect_tokens(ast: Any, candidates: set) -> set:
    found = set()
    for node in _walk_lists(ast):
        for item in node:
            if isinstance(item, str) and item in candidates:
                found.add(item)
    if isinstance(ast, str) and ast in candidates:
        found.add(ast)
    return found


def apply_mapping(
    domain_ast: Any,
    problem_ast: Any,
    mapping: Mapping,
) -> Tuple[Any, Any]:
    """Rename both ASTs using ``mapping``.

    Renaming is token-based but safe because every category is guaranteed to
    have disjoint source names (checked by V2 of the validator).
    """
    table = _token_table(mapping)
    themed_domain = _rename_ast(copy.deepcopy(domain_ast), table)
    themed_problem = _rename_ast(copy.deepcopy(problem_ast), table)

    remaining = _collect_tokens(themed_domain, _source_symbols(mapping))
    remaining |= _collect_tokens(themed_problem, _source_symbols(mapping))
    if remaining:
        raise UnmappedSymbolsError(
            "unmapped abstract symbols remain: " + ", ".join(sorted(remaining)[:10])
        )
    return themed_domain, themed_problem


def invert_mapping(mapping: Mapping) -> Mapping:
    """Build the inverse rename mapping used by structural-equivalence checks."""
    inverse = Mapping(
        domain={v: k for k, v in mapping.domain.items()},
        problem={v: k for k, v in mapping.problem.items()},
        types={v: k for k, v in mapping.types.items()},
        predicates={v: k for k, v in mapping.predicates.items()},
        actions={v: k for k, v in mapping.actions.items()},
        constants={v: k for k, v in mapping.constants.items()},
        objects={v: k for k, v in mapping.objects.items()},
        variables={v: k for k, v in mapping.variables.items()},
        predicate_registers=dict(mapping.predicate_registers),
        pack_id=mapping.pack_id,
        pack_version=mapping.pack_version,
    )
    return inverse


# ==========================================
# 10. Plan renaming
# ==========================================

_PLAN_LINE_RE = re.compile(
    r"^(?P<prefix>\s*(?:\d+:\s*)?)\((?P<body>[^()]*)\)(?P<suffix>\s*(?:\[[^\]]*\])?)\s*$"
)


def rename_plan(gold_plan_text: str, mapping: Mapping) -> Tuple[str, Dict[str, Any]]:
    """Rename plan actions/objects without invoking a planner."""
    report: Dict[str, Any] = {
        "lines_total": 0,
        "steps_parsed": 0,
        "steps_changed": 0,
        "unmapped_actions": [],
        "unmapped_objects": [],
        "unparsable_lines": 0,
    }
    output_lines: List[str] = []
    action_map = mapping.actions
    argument_map: Dict[str, str] = {}
    argument_map.update(mapping.constants)
    argument_map.update(mapping.objects)

    for line in gold_plan_text.splitlines():
        report["lines_total"] += 1
        match = _PLAN_LINE_RE.match(line)
        if not match:
            output_lines.append(line)
            if line.strip() and not line.lstrip().startswith(";"):
                report["unparsable_lines"] += 1
            continue

        body = match.group("body").strip()
        tokens = body.split()
        if not tokens:
            output_lines.append(line)
            report["unparsable_lines"] += 1
            continue

        action = tokens[0]
        if action not in action_map:
            report["unmapped_actions"].append(action)
            raise UnmappedPlanActionError(f"plan action is not mapped: {action}")

        new_tokens = [action_map[action]]
        changed = action_map[action] != action
        for argument in tokens[1:]:
            if argument not in argument_map:
                report["unmapped_objects"].append(argument)
                raise UnmappedPlanObjectError(f"plan argument is not mapped: {argument}")
            mapped = argument_map[argument]
            new_tokens.append(mapped)
            changed = changed or mapped != argument

        report["steps_parsed"] += 1
        if changed:
            report["steps_changed"] += 1
        output_lines.append(
            f"{match.group('prefix')}({' '.join(new_tokens)}){match.group('suffix')}"
        )

    trailing_newline = "\n" if gold_plan_text.endswith("\n") else ""
    return "\n".join(output_lines) + trailing_newline, report


# ==========================================
# 11. Backwards-compatible API
# ==========================================

class SemanticMapper:
    """Backwards-compatible facade over the pure mapper functions.

    ``seed`` is accepted for API compatibility but is intentionally unused:
    the mapping is deterministic and does not depend on a random seed.
    """

    def __init__(
        self,
        domain_ast: Any,
        problem_ast: Any,
        seed: int = 42,
        pack: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.domain = copy.deepcopy(domain_ast)
        self.problem = copy.deepcopy(problem_ast)
        self.seed = seed  # deprecated, kept for compatibility
        self.pack = pack if pack is not None else load_pack()
        self.profile = extract_profile(self.domain, self.problem)
        self.mapping = build_mapping(self.profile, self.pack)

    def apply(self) -> Tuple[Any, Any]:
        return apply_mapping(self.domain, self.problem, self.mapping)


# ==========================================
# 11. Folder grounding (shared core)
# ==========================================

def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp_path, path)


def _read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _ground_folder(
    input_dir: str,
    output_dir: str,
    pack: Dict[str, Any],
    *,
    verify_planner: bool = False,
    planner_dir: str = "downward",
    instance_id: Optional[str] = None,
    planner_on_missing_plan: bool = False,
) -> Tuple[Mapping, Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Ground one abstract instance into ``output_dir`` and validate it.

    Returns ``(mapping, report, plan_report, planner_result)``.  The planner is
    only invoked here when the input has no gold plan and
    ``planner_on_missing_plan`` is true; otherwise verification, if requested,
    happens inside :func:`semantic_validate.validate_instance`.
    """
    in_domain = os.path.join(input_dir, "domain.pddl")
    in_problem = os.path.join(input_dir, "problem.pddl")
    in_plan = os.path.join(input_dir, "gold_plan.txt")

    domain_ast = parse_pddl(_read_text(in_domain))
    problem_ast = parse_pddl(_read_text(in_problem))
    plan_text = _read_text(in_plan)

    profile = extract_profile(domain_ast, problem_ast)
    mapping = build_mapping(profile, pack)
    themed_domain, themed_problem = apply_mapping(domain_ast, problem_ast, mapping)

    if plan_text:
        themed_plan, plan_report = rename_plan(plan_text, mapping)
    else:
        themed_plan = ""
        plan_report = {
            "lines_total": 0,
            "steps_parsed": 0,
            "steps_changed": 0,
            "unmapped_actions": [],
            "unmapped_objects": [],
            "unparsable_lines": 0,
        }

    os.makedirs(output_dir, exist_ok=True)
    _atomic_write_text(
        os.path.join(output_dir, "domain.pddl"), unparse_pddl(themed_domain)
    )
    _atomic_write_text(
        os.path.join(output_dir, "problem.pddl"), unparse_pddl(themed_problem)
    )
    _atomic_write_text(os.path.join(output_dir, "gold_plan.txt"), themed_plan)

    planner_result: Optional[Dict[str, Any]] = None
    if not plan_text and planner_on_missing_plan:
        from step_generator.downward_utils import run_fast_downward, FALLBACK_MODE

        planner_result = run_fast_downward(
            domain_file=os.path.join(output_dir, "domain.pddl"),
            problem_file=os.path.join(output_dir, "problem.pddl"),
            plan_file=os.path.join(output_dir, "planner_plan.txt"),
            mode="lama-first",
            planner_dir=planner_dir,
            fallback_mode=FALLBACK_MODE,
        )

    from step_generator.semantic_validate import validate_instance, write_artifacts

    report = validate_instance(
        in_domain,
        in_problem,
        in_plan if os.path.exists(in_plan) else None,
        output_dir,
        mapping,
        pack=pack,
        verify_planner=verify_planner,
        planner_dir=planner_dir,
        plan_report=plan_report,
        instance_id=instance_id,
    )
    write_artifacts(output_dir, mapping, report, instance_id=instance_id)
    return mapping, report, plan_report, planner_result


def apply_semantics_and_replan(
    folder_path: str,
    output_path: str,
    planner_dir: str = "downward",
    seed: int = 42,
    *,
    pack_path: Optional[str] = None,
    verify_planner: bool = False,
) -> Optional[Dict[str, Any]]:
    """Apply semantics to a generated folder and write the themed layout.

    The gold plan is renamed by default (cheap and length-preserving).  If the
    plan is missing it is regenerated with Fast Downward.  ``verify_planner``
    asks the validator to re-solve the themed instance as an independent check.
    """
    in_domain = os.path.join(folder_path, "domain.pddl")
    in_problem = os.path.join(folder_path, "problem.pddl")
    if not os.path.exists(in_domain) or not os.path.exists(in_problem):
        print(f"[SKIP] no PDDL files in {folder_path}")
        return None

    pack = load_pack(pack_path)
    mapping, report, _, planner_result = _ground_folder(
        folder_path,
        output_path,
        pack,
        verify_planner=verify_planner,
        planner_dir=planner_dir,
        instance_id=os.path.basename(os.path.normpath(output_path)),
        planner_on_missing_plan=True,
    )

    plan_details = report.get("checks", {}).get("V6_plan", {}).get("details", {})
    steps = plan_details.get("steps_after")
    if steps is None and planner_result is not None:
        steps = planner_result.get("steps")
    return {
        "success": report.get("status") == "ok",
        "steps": steps,
        "mapping": mapping,
        "report": report,
        "planner": planner_result,
    }


# ==========================================
# 12. Batch runner over a tree of instances
# ==========================================

MANIFEST_HEADER = [
    "topology", "config", "instance", "status", "checks_passed",
    "steps_abstract", "steps_semantic", "pack_version",
]


def discover_instances(abstract_root: str) -> List[str]:
    """Return relative instance directories in deterministic order."""
    instances: List[str] = []
    for dirpath, dirnames, filenames in os.walk(abstract_root):
        dirnames.sort()
        if "domain.pddl" in filenames and "problem.pddl" in filenames:
            rel = os.path.relpath(dirpath, abstract_root)
            if rel == ".":
                rel = ""
            instances.append(rel)
    return sorted(instances)


def _atomic_write_manifest(path: str, rows: List[Dict[str, str]]) -> None:
    import csv

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["instance"]):
            writer.writerow(row)
    os.replace(tmp_path, path)


def _split_instance(instance: str) -> Tuple[str, str]:
    parts = [part for part in instance.replace("\\", "/").split("/") if part]
    if not parts:
        return "", ""
    topology = parts[0] if len(parts) > 1 else parts[0]
    config = parts[-1]
    return topology, config


def _row_from_report(instance: str, report: Dict[str, Any]) -> Dict[str, str]:
    from step_generator.semantic_validate import checks_passed

    topology, config = _split_instance(instance)
    details = report.get("checks", {}).get("V6_plan", {}).get("details", {})
    total_checks = len(report.get("checks", {})) or 6
    return {
        "topology": topology,
        "config": config,
        "instance": instance,
        "status": report.get("status", "failed"),
        "checks_passed": f"{checks_passed(report)}/{total_checks}",
        "steps_abstract": str(details.get("steps_before", "")),
        "steps_semantic": str(details.get("steps_after", "")),
        "pack_version": str(report.get("pack_version", "")),
    }


def process_instance(
    abstract_root: str,
    output_root: str,
    instance: str,
    pack: Dict[str, Any],
    verify_planner: bool,
    planner_dir: str,
    force: bool,
) -> Dict[str, str]:
    """Ground one instance, resuming from a valid ``report.json`` when possible."""
    input_dir = os.path.join(abstract_root, instance) if instance else abstract_root
    output_dir = os.path.join(output_root, instance) if instance else output_root
    report_path = os.path.join(output_dir, "report.json")

    if not force and os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if (
                existing.get("status") == "ok"
                and str(existing.get("pack_version")) == str(pack.get("version"))
                and str(existing.get("pack_id")) == str(pack.get("pack_id"))
            ):
                return _row_from_report(instance, existing)
        except (OSError, ValueError):
            pass

    try:
        _, report, _, _ = _ground_folder(
            input_dir,
            output_dir,
            pack,
            verify_planner=verify_planner,
            planner_dir=planner_dir,
            instance_id=instance,
            planner_on_missing_plan=False,
        )
        return _row_from_report(instance, report)
    except Exception as exc:  # noqa: BLE001 - one bad instance must not stop the run
        from step_generator.semantic_validate import write_artifacts

        report = {
            "instance_id": instance,
            "status": "failed",
            "pack_id": pack.get("pack_id", ""),
            "pack_version": pack.get("version", ""),
            "checks": {},
            "counts": {},
            "warnings": [f"{type(exc).__name__}: {exc}"],
        }
        os.makedirs(output_dir, exist_ok=True)
        write_artifacts(
            output_dir,
            Mapping(
                pack_id=pack.get("pack_id", ""),
                pack_version=pack.get("version", ""),
            ),
            report,
            instance_id=instance,
        )
        return _row_from_report(instance, report)


def parse_args(argv: Optional[List[str]] = None) -> Any:
    import argparse

    parser = argparse.ArgumentParser(description="Static PDDL semantic grounding")
    parser.add_argument("--abstract-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--pack", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--verify-planner", choices=["none", "sample", "all"], default="none"
    )
    parser.add_argument("--planner-dir", default="downward")
    parser.add_argument("--only", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def run(
    abstract_root: str,
    output_root: str,
    *,
    pack_path: Optional[str] = None,
    workers: int = 1,
    verify_planner: str = "none",
    planner_dir: str = "downward",
    only: Optional[str] = None,
    force: bool = False,
) -> int:
    """Ground every instance under ``abstract_root`` into ``output_root``.

    Mirrors the relative directory structure, keeps a resumable ``manifest.csv``
    and returns ``0`` when every instance succeeded, ``1`` otherwise, ``2`` for
    configuration errors.
    """
    try:
        pack = load_pack(pack_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[CONFIG] cannot load pack: {exc}", file=sys.stderr)
        return 2

    pack_errors = validate_pack(pack)
    if pack_errors:
        print("[CONFIG] invalid pack:", file=sys.stderr)
        for error in pack_errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    if not os.path.isdir(abstract_root):
        print(
            f"[CONFIG] abstract root does not exist: {abstract_root}",
            file=sys.stderr,
        )
        return 2

    instances = discover_instances(abstract_root)
    if only:
        prefix = only.replace("\\", "/").strip("/")
        instances = [
            instance for instance in instances
            if instance.replace("\\", "/") == prefix
            or instance.replace("\\", "/").startswith(prefix + "/")
        ]
    if not instances:
        print("[CONFIG] no instances to process", file=sys.stderr)
        return 2

    verify_ids = set()
    if verify_planner == "all":
        verify_ids = set(instances)
    elif verify_planner == "sample":
        seen_pairs = set()
        for instance in instances:
            pair = _split_instance(instance)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                verify_ids.add(instance)

    manifest_path = os.path.join(output_root, "manifest.csv")
    rows: List[Dict[str, str]] = []
    worker_count = max(1, workers)

    def task(instance: str) -> Dict[str, str]:
        return process_instance(
            abstract_root,
            output_root,
            instance,
            pack,
            verify_planner=instance in verify_ids,
            planner_dir=planner_dir,
            force=force,
        )

    if worker_count == 1:
        for instance in instances:
            rows.append(task(instance))
            _atomic_write_manifest(manifest_path, rows)
            print(f"[{rows[-1]['status']}] {instance}")
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(task, instance): instance for instance in instances}
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                _atomic_write_manifest(manifest_path, rows)
                print(f"[{row['status']}] {row['instance']}")

    failed = [row for row in rows if row["status"] != "ok"]
    print(
        f"Done: {len(rows) - len(failed)} ok, {len(failed)} failed "
        f"({len(rows)} total)"
    )
    return 0 if not failed else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return run(
        args.abstract_root,
        args.output_root,
        pack_path=args.pack,
        workers=args.workers,
        verify_planner=args.verify_planner,
        planner_dir=args.planner_dir,
        only=args.only,
        force=args.force,
    )


if __name__ == "__main__":
    raise SystemExit(main())

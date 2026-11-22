"""Fail-closed validation for the semantic grounding stage.

Implements checks V1--V6 from ``spec/chanches/semantic_mapper.md`` plus a
non-blocking static lint.  The central check is V5: reverse the rename mapping,
canonicalise the resulting profile and compare it with the original profile.
If they match, only names changed -- structure is untouched.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from pddl_parser import parse_pddl
from step_generator.semantic_mapper import (
    MAX_NAME_LEN,
    NAME_RE,
    Mapping,
    SemanticProfile,
    apply_mapping,
    build_mapping,
    extract_profile,
    invert_mapping,
    rename_plan,
)

_PLAN_LINE_RE = re.compile(r"^\s*(?:\d+:\s*)?\(([^()]*)\)\s*(?:\[[^\]]*\])?\s*$")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VARIABLE_RE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*")


# ==========================================
# Profile canonicalisation
# ==========================================

def _sexpr(node: Any) -> Any:
    if isinstance(node, list):
        return tuple(_sexpr(item) for item in node)
    return str(node)


def canonical_profile(profile: SemanticProfile) -> Dict[str, Any]:
    """Order-insensitive canonical form used by V5."""
    predicates = {}
    for name in sorted(profile.predicates):
        pred = profile.predicates[name]
        predicates[name] = (len(pred.args), tuple(arg.type for arg in pred.args))

    actions = {}
    for name in sorted(profile.actions):
        action = profile.actions[name]
        actions[name] = (
            tuple((param.name, param.type) for param in action.params),
            _sexpr(action.precondition),
            _sexpr(action.effect),
        )

    return {
        "types": tuple(sorted(profile.types.items())),
        "predicates": predicates,
        "actions": actions,
        "constants": tuple(sorted(profile.constants.items())),
        "objects": tuple(sorted(profile.objects.items())),
        "init_facts": tuple(sorted(_sexpr(fact) for fact in profile.init_facts)),
        "goal": _sexpr(profile.goal_ast),
    }


# ==========================================
# Individual checks
# ==========================================

def _ok(details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"status": "ok", "details": details or {}}


def _failed(details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"status": "failed", "details": details or {}}


def _check_v2_injective(mapping: Mapping) -> Dict[str, Any]:
    categories = {
        "domain": mapping.domain,
        "problem": mapping.problem,
        "types": mapping.types,
        "predicates": mapping.predicates,
        "actions": mapping.actions,
        "constants": mapping.constants,
        "objects": mapping.objects,
    }
    problems: List[str] = []
    seen: Dict[str, str] = {}
    for category, table in categories.items():
        values = list(table.values())
        if len(values) != len(set(values)):
            duplicates = sorted({v for v in values if values.count(v) > 1})
            problems.append(f"{category}: duplicate values {duplicates[:5]}")
        for value in values:
            if value in seen:
                problems.append(
                    f"cross-category collision {value!r}: {seen[value]} and {category}"
                )
            else:
                seen[value] = category

    variable_values = list(mapping.variables.values())
    if len(variable_values) != len(set(variable_values)):
        problems.append("variables: duplicate values")
    return _ok({"problems": problems}) if not problems else _failed({"problems": problems})


def _check_v3_format(mapping: Mapping) -> Dict[str, Any]:
    problems: List[str] = []
    tables = {
        "domain": mapping.domain,
        "problem": mapping.problem,
        "types": mapping.types,
        "predicates": mapping.predicates,
        "actions": mapping.actions,
        "constants": mapping.constants,
        "objects": mapping.objects,
    }
    for category, table in tables.items():
        for value in table.values():
            if not NAME_RE.match(value):
                problems.append(f"{category}: {value!r} does not match lower_snake_case")
            if len(value) > MAX_NAME_LEN:
                problems.append(f"{category}: {value!r} is longer than {MAX_NAME_LEN}")
            if "__" in value:
                problems.append(f"{category}: {value!r} contains '__'")

    for value in mapping.variables.values():
        bare = value[1:] if value.startswith("?") else value
        if not NAME_RE.match(bare):
            problems.append(f"variables: {value!r} does not match lower_snake_case")
        if len(bare) > MAX_NAME_LEN:
            problems.append(f"variables: {value!r} is longer than {MAX_NAME_LEN}")
        if "__" in bare:
            problems.append(f"variables: {value!r} contains '__'")

    return _ok({"problems": problems}) if not problems else _failed({"problems": problems})


def _check_v4_leaks(
    texts: Dict[str, str], mapping: Mapping, leak_patterns: List[str]
) -> Dict[str, Any]:
    patterns = [re.compile(pattern) for pattern in leak_patterns]
    source_symbols = set()
    for table in (
        mapping.types, mapping.predicates, mapping.actions,
        mapping.constants, mapping.objects, mapping.variables,
    ):
        source_symbols.update(table.keys())

    variable_sources = set(mapping.variables.keys())
    leaks: List[str] = []
    for filename, text in texts.items():
        tokens = set(_TOKEN_RE.findall(text))
        for token in sorted(tokens):
            if any(pattern.match(token) for pattern in patterns):
                leaks.append(f"{filename}: {token}")
            elif token in source_symbols:
                leaks.append(f"{filename}: abstract token {token}")
        for variable in sorted(set(_VARIABLE_RE.findall(text))):
            if variable in variable_sources:
                leaks.append(f"{filename}: abstract variable {variable}")
    return _ok({"leaks": leaks}) if not leaks else _failed({"leaks": leaks})


def _check_v5_equivalence(
    original_profile: SemanticProfile,
    themed_domain: Any,
    themed_problem: Any,
    mapping: Mapping,
) -> Dict[str, Any]:
    inverse = invert_mapping(mapping)
    restored_domain, restored_problem = apply_mapping(
        themed_domain, themed_problem, inverse
    )
    restored = extract_profile(restored_domain, restored_problem)
    original_canonical = canonical_profile(original_profile)
    restored_canonical = canonical_profile(restored)

    if original_canonical == restored_canonical:
        return _ok({})

    differences = []
    for key in original_canonical:
        if original_canonical[key] != restored_canonical.get(key):
            differences.append(key)
    return _failed({"different_sections": differences})


def count_plan_steps(text: str) -> int:
    count = 0
    for line in text.splitlines():
        if _PLAN_LINE_RE.match(line):
            count += 1
    return count


def _check_v6_plan(
    original_plan_path: Optional[str],
    themed_plan_path: str,
    mapping: Mapping,
    plan_report: Optional[Dict[str, Any]],
    themed_domain_path: str,
    themed_problem_path: str,
    verify_planner: bool,
    planner_dir: str,
) -> Dict[str, Any]:
    details: Dict[str, Any] = {}
    if not original_plan_path or not os.path.exists(original_plan_path):
        details["plan_available"] = False
        return _ok(details)

    with open(original_plan_path, "r", encoding="utf-8") as handle:
        original_text = handle.read()
    with open(themed_plan_path, "r", encoding="utf-8") as handle:
        themed_text = handle.read()

    if plan_report is None:
        _, plan_report = rename_plan(original_text, mapping)

    steps_before = count_plan_steps(original_text)
    steps_after = count_plan_steps(themed_text)
    details.update({
        "plan_available": True,
        "steps_before": steps_before,
        "steps_after": steps_after,
        "plan_report": plan_report,
    })

    if plan_report.get("unmapped_actions") or plan_report.get("unmapped_objects"):
        return _failed(details)
    if steps_before != steps_after:
        return _failed(details)

    if verify_planner:
        from step_generator.downward_utils import run_fast_downward, FALLBACK_MODE

        with tempfile.TemporaryDirectory(prefix="semantic_verify_") as tmp:
            plan_path = os.path.join(tmp, "sas_plan")
            result = run_fast_downward(
                domain_file=os.path.abspath(themed_domain_path),
                problem_file=os.path.abspath(themed_problem_path),
                plan_file=plan_path,
                mode="lama-first",
                planner_dir=planner_dir,
                fallback_mode=FALLBACK_MODE,
            )
            details["planner"] = {
                "success": result.get("success"),
                "steps": result.get("steps"),
                "timeout": result.get("timeout", False),
            }
            if not result.get("success"):
                return _failed(details)
            if result.get("steps") != steps_before:
                # LAMA-first is not an optimal planner, and the suboptimal
                # datasets contain intentionally non-optimal gold plans.  A
                # different length only means the re-solve found another valid
                # plan, so record it as information instead of failing V6.
                details["planner_length_mismatch"] = True
                details["planner_length_note"] = (
                    "non-optimal planner found a valid plan of a different length"
                )

    return _ok(details)


# ==========================================
# Lint
# ==========================================

def _lint(mapping: Mapping, pack: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    lint = (pack or {}).get("lint") or {}

    allowed_predicate_prefixes = tuple(lint.get("predicate_prefixes") or ())
    if allowed_predicate_prefixes:
        for source, value in mapping.predicates.items():
            if not value.startswith(allowed_predicate_prefixes):
                warnings.append(f"predicate {source} -> {value!r}: unexpected register")

    allowed_action_prefixes = tuple(lint.get("action_prefixes") or ())
    if allowed_action_prefixes:
        for source, value in mapping.actions.items():
            if not value.startswith(allowed_action_prefixes):
                warnings.append(f"action {source} -> {value!r}: does not start with a verb")

    allowed_type_suffixes = tuple(lint.get("type_suffixes") or ())
    if allowed_type_suffixes:
        for source, value in mapping.types.items():
            if not value.endswith(allowed_type_suffixes):
                warnings.append(f"type {source} -> {value!r}: unexpected type category")

    for fallback in mapping.fallbacks:
        warnings.append(
            f"L5 fallback: {fallback['category']} {fallback['source']!r} -> "
            f"{fallback['assigned']!r}"
        )
    return warnings


# ==========================================
# Public validation entry point
# ==========================================

def validate_instance(
    original_domain_path: str,
    original_problem_path: str,
    original_plan_path: Optional[str],
    themed_dir: str,
    mapping: Mapping,
    pack: Optional[Dict[str, Any]] = None,
    verify_planner: bool = False,
    planner_dir: str = "downward",
    plan_report: Optional[Dict[str, Any]] = None,
    instance_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run V1--V6 on one semantic instance and return a report dictionary."""
    themed_domain_path = os.path.join(themed_dir, "domain.pddl")
    themed_problem_path = os.path.join(themed_dir, "problem.pddl")
    themed_plan_path = os.path.join(themed_dir, "gold_plan.txt")

    report: Dict[str, Any] = {
        "instance_id": instance_id,
        "status": "failed",
        "pack_id": mapping.pack_id,
        "pack_version": mapping.pack_version,
        "checks": {},
        "counts": {},
        "warnings": [],
    }

    # V1 -- parse
    try:
        with open(original_domain_path, "r", encoding="utf-8") as handle:
            original_domain_text = handle.read()
        with open(original_problem_path, "r", encoding="utf-8") as handle:
            original_problem_text = handle.read()
        with open(themed_domain_path, "r", encoding="utf-8") as handle:
            themed_domain_text = handle.read()
        with open(themed_problem_path, "r", encoding="utf-8") as handle:
            themed_problem_text = handle.read()
        themed_plan_text = ""
        if os.path.exists(themed_plan_path):
            with open(themed_plan_path, "r", encoding="utf-8") as handle:
                themed_plan_text = handle.read()

        original_domain = parse_pddl(original_domain_text)
        original_problem = parse_pddl(original_problem_text)
        themed_domain = parse_pddl(themed_domain_text)
        themed_problem = parse_pddl(themed_problem_text)

        def _header(ast, kind):
            header = next(
                (item for item in ast[1:]
                 if isinstance(item, list) and item and item[0] == kind),
                None,
            )
            return header[1] if header and len(header) > 1 else None

        domain_name = _header(themed_domain, "domain")
        problem_domain = _header(themed_problem, ":domain")
        if domain_name != problem_domain:
            raise ValueError(
                f"problem :domain {problem_domain!r} does not match domain {domain_name!r}"
            )
        report["checks"]["V1_parse"] = _ok({
            "domain": themed_domain[0] == "define",
            "problem": themed_problem[0] == "define",
            "domain_reference": problem_domain,
        })
    except Exception as exc:  # noqa: BLE001 - reports must never crash the runner
        report["checks"]["V1_parse"] = _failed({"error": str(exc)})
        report["warnings"] = _lint(mapping, pack or {})
        return report

    original_profile = extract_profile(original_domain, original_problem)

    # V2 -- injectivity and collisions
    report["checks"]["V2_injective"] = _check_v2_injective(mapping)

    # V3 -- name format
    report["checks"]["V3_format"] = _check_v3_format(mapping)

    # V4 -- abstraction leaks
    lint = (pack or {}).get("lint") or {}
    report["checks"]["V4_no_leaks"] = _check_v4_leaks(
        {
            "domain.pddl": themed_domain_text,
            "problem.pddl": themed_problem_text,
            "gold_plan.txt": themed_plan_text,
        },
        mapping,
        lint.get("leak_patterns") or [],
    )

    # V5 -- structural equivalence through inverse mapping
    report["checks"]["V5_equivalence"] = _check_v5_equivalence(
        original_profile, themed_domain, themed_problem, mapping
    )

    # V6 -- plan invariants
    report["checks"]["V6_plan"] = _check_v6_plan(
        original_plan_path,
        themed_plan_path,
        mapping,
        plan_report,
        themed_domain_path,
        themed_problem_path,
        verify_planner,
        planner_dir,
    )

    report["counts"] = {
        "types": len(mapping.types),
        "predicates": len(mapping.predicates),
        "actions": len(mapping.actions),
        "constants": len(mapping.constants),
        "objects": len(mapping.objects),
        "renamed_tokens": sum(
            len(table) for table in (
                mapping.types, mapping.predicates, mapping.actions,
                mapping.constants, mapping.objects, mapping.variables,
            )
        ),
        "fallbacks": len(mapping.fallbacks),
    }
    report["warnings"] = _lint(mapping, pack or {})
    report["status"] = "ok" if all(
        check["status"] == "ok" for check in report["checks"].values()
    ) else "failed"
    return report


def checks_passed(report: Dict[str, Any]) -> int:
    return sum(
        1 for check in report.get("checks", {}).values() if check.get("status") == "ok"
    )


def write_artifacts(
    output_path: str,
    mapping: Mapping,
    report: Dict[str, Any],
    instance_id: Optional[str] = None,
) -> None:
    """Write ``mapping.json`` and ``report.json`` next to the themed PDDL files."""
    os.makedirs(output_path, exist_ok=True)
    mapping_path = os.path.join(output_path, "mapping.json")
    report_path = os.path.join(output_path, "report.json")

    def atomic_write(path: str, payload: Dict[str, Any]) -> None:
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)

    atomic_write(mapping_path, mapping.to_dict(instance_id=instance_id))
    atomic_write(report_path, report)

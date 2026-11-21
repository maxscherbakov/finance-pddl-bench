"""Prompts for the LLM planning smoke run.

Two templates are available:

``PROMPT_TEMPLATE_BASIC``
    Minimal, dataset-agnostic prompt (domain + problem only).
``PROMPT_TEMPLATE_NEW``
    Few-shot prompt taken from the end-to-end plan-generation appendix of
    Corrêa, Pereira & Seipp, "Classical Planning with LLM-Generated
    Heuristics" (NeurIPS 2025).  It shows the model the Gripper and Logistics
    domains, one instance per domain, and a valid plan for each instance.

``PROMPT_TEMPLATE`` points to the new template, so existing callers keep
working::

    prompt = build_prompt(case["domain_pddl"], case["problem_pddl"])

The target domain name is extracted from the PDDL domain automatically; the
example domain/instance/plan values can also be overridden through keyword
arguments.
"""

from __future__ import annotations

import re

PROMPT_TEMPLATE_BASIC = """You are an expert automated planner. Solve the PDDL planning task below.

DOMAIN:
{domain_pddl}

PROBLEM:
{problem_pddl}

Instructions:
1. Build a valid plan that starts from the initial state and satisfies the goal.
2. Use only actions and objects declared in the domain/problem. Respect all
   preconditions and effects, including quantified and conditional ones.
3. Prefer a shortest valid plan. Do not add actions that are not needed.
4. Return ONLY the final plan, one ground action per line, in the exact form:

(action_name arg1 arg2 ...)

Do not include explanations, markdown fences, step numbers, comments,
or any text other than the plan lines.
"""

PROMPT_TEMPLATE_NEW = """<problem-description>
You are a highly-skilled professor in AI planning searching a plan for a PDDL task from the domain <domain>{domain_name}</domain>. You will be given the PDDL domain and the PDDL instance, and you need to return the plan in the format shown below. Next, you will receive a sequence of examples for your task and finally the definition of the {domain_name} domain.
</problem-description>

This is the PDDL domain file of the {domain_name} domain:
<domain-file>
{domain_pddl}
</domain-file>

This is the PDDL instance file, for which you need to find a plan:
<instance-file-1>
{problem_pddl}
</instance-file-1>

This is the PDDL domain file of another domain, called Gripper, which serves as an example:
<gripper-domain-file>
{gripper_domain_pddl}
</gripper-domain-file>

This is an example of an instance file from the Gripper domain:
<gripper-instance-file-example>
{gripper_problem_pddl}
</gripper-instance-file-example>

This is a plan for the Gripper instance above:
<plan-gripper>
{gripper_plan}
</plan-gripper>

This is the PDDL domain file of another domain, called Logistics, to serve as a second example:
<logistics-domain-file>
{logistics_domain_pddl}
</logistics-domain-file>

This is an example of an instance file from the Logistics domain:
<logistics-instance-file-example>
{logistics_problem_pddl}
</logistics-instance-file-example>

This is a plan for the Logistics instance above:
<plan-logistics>
{logistics_plan}
</plan-logistics>

Provide only the plan for the given instance. Here is a checklist to help you with your task:
1) The plan must be in the same format as the examples above.
2) Use the tags "<plan>...</plan>" around the plan.
3) The actions in the plan must be from the set of actions in the domain {domain_name}, that is, they must use the same name and same number of parameters as one of the action schemas.
4) The plan must be valid, that is, each action must be applicable in the state it is applied in and the plan must end in a goal state."""

PROMPT_TEMPLATE = PROMPT_TEMPLATE_NEW


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------

GRIPPER_DOMAIN_PDDL = """(define (domain gripper-strips)
  (:requirements :strips)
  (:predicates
    (room ?r)
    (ball ?b)
    (gripper ?g)
    (at-robby ?r)
    (at ?b ?r)
    (free ?g)
    (carry ?o ?g))

  (:action move
    :parameters (?from ?to)
    :precondition (and (room ?from) (room ?to) (at-robby ?from))
    :effect (and (at-robby ?to) (not (at-robby ?from))))

  (:action pick
    :parameters (?obj ?room ?gripper)
    :precondition (and
      (ball ?obj) (room ?room) (gripper ?gripper)
      (at ?obj ?room) (at-robby ?room) (free ?gripper))
    :effect (and
      (carry ?obj ?gripper)
      (not (at ?obj ?room))
      (not (free ?gripper))))

  (:action drop
    :parameters (?obj ?room ?gripper)
    :precondition (and
      (ball ?obj) (room ?room) (gripper ?gripper)
      (carry ?obj ?gripper) (at-robby ?room))
    :effect (and
      (at ?obj ?room)
      (free ?gripper)
      (not (carry ?obj ?gripper)))))"""

GRIPPER_PROBLEM_PDDL = """(define (problem strips-gripper-x-1)
  (:domain gripper-strips)
  (:objects rooma roomb ball1 ball2 ball3 ball4 left right)
  (:init
    (room rooma)
    (room roomb)
    (ball ball1)
    (ball ball2)
    (ball ball3)
    (ball ball4)
    (gripper left)
    (gripper right)
    (at-robby rooma)
    (free left)
    (free right)
    (at ball1 rooma)
    (at ball2 rooma)
    (at ball3 rooma)
    (at ball4 rooma))
  (:goal (and
    (at ball1 roomb)
    (at ball2 roomb)
    (at ball3 roomb)
    (at ball4 roomb))))"""

GRIPPER_PLAN = """(pick ball1 rooma left)
(pick ball2 rooma right)
(move rooma roomb)
(drop ball1 roomb left)
(drop ball2 roomb right)
(move roomb rooma)
(pick ball3 rooma left)
(pick ball4 rooma right)
(move rooma roomb)
(drop ball3 roomb left)
(drop ball4 roomb right)"""


LOGISTICS_DOMAIN_PDDL = """(define (domain logistics)
  (:requirements :strips :typing)
  (:types
    truck airplane - vehicle
    package vehicle - physobj
    airport - location
    city location physobj - object)
  (:predicates
    (in-city ?loc - location ?city - city)
    (at ?obj - physobj ?loc - location)
    (in ?pkg - package ?veh - vehicle))

  (:action load-truck
    :parameters (?pkg - package ?truck - truck ?loc - location)
    :precondition (and (at ?truck ?loc) (at ?pkg ?loc))
    :effect (and (not (at ?pkg ?loc)) (in ?pkg ?truck)))

  (:action load-airplane
    :parameters (?pkg - package ?airplane - airplane ?loc - location)
    :precondition (and (at ?airplane ?loc) (at ?pkg ?loc))
    :effect (and (not (at ?pkg ?loc)) (in ?pkg ?airplane)))

  (:action unload-truck
    :parameters (?pkg - package ?truck - truck ?loc - location)
    :precondition (and (at ?truck ?loc) (in ?pkg ?truck))
    :effect (and (not (in ?pkg ?truck)) (at ?pkg ?loc)))

  (:action unload-airplane
    :parameters (?pkg - package ?airplane - airplane ?loc - location)
    :precondition (and (at ?airplane ?loc) (in ?pkg ?airplane))
    :effect (and (not (in ?pkg ?airplane)) (at ?pkg ?loc)))

  (:action drive-truck
    :parameters (?truck - truck ?from - location ?to - location ?city - city)
    :precondition (and
      (at ?truck ?from)
      (in-city ?from ?city)
      (in-city ?to ?city))
    :effect (and (not (at ?truck ?from)) (at ?truck ?to)))

  (:action fly-airplane
    :parameters (?airplane - airplane ?from - airport ?to - airport)
    :precondition (at ?airplane ?from)
    :effect (and (not (at ?airplane ?from)) (at ?airplane ?to))))"""

LOGISTICS_PROBLEM_PDDL = """(define (problem strips-log-y-1)
  (:domain logistics)
  (:objects
    package1 - package
    truck1 - truck
    airplane1 - airplane
    city1 city2 - city
    depot1 - location
    airport1 airport2 - airport)
  (:init
    (in-city depot1 city1)
    (in-city airport1 city1)
    (in-city airport2 city2)
    (at package1 depot1)
    (at truck1 depot1)
    (at airplane1 airport1))
  (:goal (and (at package1 airport2))))"""

LOGISTICS_PLAN = """(load-truck package1 truck1 depot1)
(drive-truck truck1 depot1 airport1 city1)
(unload-truck package1 truck1 airport1)
(load-airplane package1 airplane1 airport1)
(fly-airplane airplane1 airport1 airport2)
(unload-airplane package1 airplane1 airport2)"""


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_DOMAIN_NAME_RE = re.compile(
    r"\(\s*define\s*\(\s*domain\s+([^\s()]+)",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(
    r"\{("
    r"domain_name|domain_pddl|problem_pddl|"
    r"gripper_domain_pddl|gripper_problem_pddl|gripper_plan|"
    r"logistics_domain_pddl|logistics_problem_pddl|logistics_plan"
    r")\}"
)


def domain_name_from_pddl(domain_pddl: str) -> str:
    """Return the domain name declared in a PDDL ``define`` form."""
    match = _DOMAIN_NAME_RE.search(domain_pddl or "")
    if not match:
        raise ValueError("Could not find '(define (domain <name>)' in domain PDDL")
    return match.group(1)


def build_prompt(
    domain_pddl: str,
    problem_pddl: str,
    template: str = PROMPT_TEMPLATE,
    *,
    domain_name: str | None = None,
    gripper_domain_pddl: str = GRIPPER_DOMAIN_PDDL,
    gripper_problem_pddl: str = GRIPPER_PROBLEM_PDDL,
    gripper_plan: str = GRIPPER_PLAN,
    logistics_domain_pddl: str = LOGISTICS_DOMAIN_PDDL,
    logistics_problem_pddl: str = LOGISTICS_PROBLEM_PDDL,
    logistics_plan: str = LOGISTICS_PLAN,
) -> str:
    """Render ``template`` for one planning task.

    ``domain_name`` is derived from ``domain_pddl`` unless supplied.  The
    example values default to the built-in Gripper and Logistics few-shot
    examples, but any of them can be overridden.  Substitution is done with a
    single regex pass rather than ``str.format``/``str.replace`` chains so
    that braces inside PDDL are not interpreted as placeholders.
    """
    values = {
        "domain_name": domain_name or domain_name_from_pddl(domain_pddl),
        "domain_pddl": domain_pddl,
        "problem_pddl": problem_pddl,
        "gripper_domain_pddl": gripper_domain_pddl,
        "gripper_problem_pddl": gripper_problem_pddl,
        "gripper_plan": gripper_plan,
        "logistics_domain_pddl": logistics_domain_pddl,
        "logistics_problem_pddl": logistics_problem_pddl,
        "logistics_plan": logistics_plan,
    }
    return _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], template)

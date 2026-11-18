"""Prompts for the LLM planning smoke run.

The prompt is intentionally dataset-agnostic: the model sees only the PDDL
domain and problem and is asked for a shortest valid plan.  Keeping the same
prompt for ``base`` / ``shuffled`` / shortcut / detour variants makes the
token and quality comparison meaningful.
"""

from __future__ import annotations

PROMPT_TEMPLATE = """You are an expert automated planner. Solve the PDDL planning task below.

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

def build_prompt(domain_pddl: str, problem_pddl: str, template: str = PROMPT_TEMPLATE) -> str:
    """Render the prompt without ``str.format`` (PDDL may contain braces)."""
    return (
        template.replace("{domain_pddl}", domain_pddl)
        .replace("{problem_pddl}", problem_pddl)
    )

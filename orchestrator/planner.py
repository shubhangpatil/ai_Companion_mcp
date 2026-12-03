"""Intent router and DAG task planner for the Maestro orchestrator."""

from __future__ import annotations

import re
from typing import Any

from llm.local_llm import generate_json_with_client
from orchestrator.engine import parse_condition
from orchestrator.registry import AgentRegistry, SkillRegistry
from orchestrator.schemas import WorkflowPlan, WorkflowStep
from skills._common import LocalLLMClient, format_sections, require_non_empty

_REF_PATTERN = re.compile(r"\$\{([A-Za-z0-9_-]+)\.[A-Za-z0-9_.-]+\}")


def _collect_referenced_steps(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, str):
        refs.update(_REF_PATTERN.findall(value))
    elif isinstance(value, list):
        for item in value:
            refs.update(_collect_referenced_steps(item))
    elif isinstance(value, dict):
        for item in value.values():
            refs.update(_collect_referenced_steps(item))
    return refs


class TaskPlanner:
    """Routes a user request to specialized agents and validates the workflow DAG."""

    def __init__(
        self,
        llm: LocalLLMClient,
        skill_registry: SkillRegistry,
        agent_registry: AgentRegistry,
        *,
        max_steps: int = 6,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        self.llm = llm
        self.skill_registry = skill_registry
        self.agent_registry = agent_registry
        self.max_steps = max_steps

    def plan(
        self,
        request: str,
        *,
        context_summary: str = "",
        max_steps: int | None = None,
    ) -> WorkflowPlan:
        cleaned_request = require_non_empty(request, "Request")
        step_limit = self.max_steps if max_steps is None else max_steps
        if step_limit <= 0:
            raise ValueError("max_steps must be > 0.")

        prompt = format_sections(
            [
                ("User Request", cleaned_request),
                ("Prior Context", context_summary),
                (
                    "Constraints",
                    f"Return a valid JSON workflow plan with at most {step_limit} steps.",
                ),
            ]
        )
        raw_plan = generate_json_with_client(
            self.llm,
            prompt,
            system_prompt=self._build_system_prompt(),
            retries=1,
        )
        plan = WorkflowPlan.from_dict(raw_plan)
        self.validate_plan(plan, max_steps=step_limit)
        return plan

    def validate_plan(self, plan: WorkflowPlan, *, max_steps: int | None = None) -> None:
        step_limit = self.max_steps if max_steps is None else max_steps
        if not plan.steps:
            raise ValueError("Workflow plan must contain at least one step.")
        if len(plan.steps) > step_limit:
            raise ValueError(
                f"Workflow plan has {len(plan.steps)} steps, exceeding limit of {step_limit}."
            )

        steps_by_id: dict[str, WorkflowStep] = {}
        for step in plan.steps:
            if step.step_id in steps_by_id:
                raise ValueError(f"Duplicate step_id '{step.step_id}' in workflow plan.")
            self.agent_registry.authorize_skill(step.agent, step.skill, self.skill_registry)
            steps_by_id[step.step_id] = step

        for step in plan.steps:
            for dep in step.depends_on:
                if dep == step.step_id:
                    raise ValueError(f"Step '{step.step_id}' cannot depend on itself.")
                if dep not in steps_by_id:
                    raise ValueError(
                        f"Step '{step.step_id}' depends on unknown step '{dep}'."
                    )

        self._assert_acyclic(steps_by_id)

        for step in plan.steps:
            ancestors = self._ancestors(step.step_id, steps_by_id)
            for ref_step in _collect_referenced_steps(step.args):
                if ref_step not in steps_by_id:
                    raise ValueError(
                        f"Step '{step.step_id}' references unknown step '{ref_step}'."
                    )
                if ref_step not in ancestors:
                    raise ValueError(
                        f"Step '{step.step_id}' references '{ref_step}' without depending on it."
                    )
            if step.condition is not None:
                cond_step, _, _, _ = parse_condition(step.condition)
                if cond_step not in ancestors:
                    raise ValueError(
                        f"Step '{step.step_id}' condition references '{cond_step}' without depending on it."
                    )

    @staticmethod
    def _assert_acyclic(steps_by_id: dict[str, WorkflowStep]) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visited:
                return
            if node_id in visiting:
                raise ValueError(f"Cycle detected in workflow plan involving '{node_id}'.")
            visiting.add(node_id)
            for dep in steps_by_id[node_id].depends_on:
                visit(dep)
            visiting.remove(node_id)
            visited.add(node_id)

        for step_id in steps_by_id:
            visit(step_id)

    @staticmethod
    def _ancestors(step_id: str, steps_by_id: dict[str, WorkflowStep]) -> set[str]:
        seen: set[str] = set()
        stack = list(steps_by_id[step_id].depends_on)
        while stack:
            dep = stack.pop()
            if dep in seen:
                continue
            seen.add(dep)
            stack.extend(steps_by_id[dep].depends_on)
        return seen

    def _build_system_prompt(self) -> str:
        agent_lines = [
            f"- {agent.name}: {agent.purpose} (allowed_skills: {', '.join(agent.allowed_skills)})"
            for agent in self.agent_registry.list_specs()
        ]
        skill_lines = [
            f"- {skill.name}: {skill.description} | args: {skill.input_hint}"
            for skill in self.skill_registry.list_specs()
        ]
        return (
            "You are Maestro, the central workflow planner for a local AI companion.\n"
            "Classify the user's intent, choose the smallest set of authorized agents and skills, "
            "and return ONLY a JSON object with this shape:\n"
            "{\n"
            '  "intent": "short_snake_case_label",\n'
            '  "goal": "concise goal description",\n'
            '  "steps": [\n'
            "    {\n"
            '      "step_id": "step_1",\n'
            '      "agent": "<agent_name>",\n'
            '      "skill": "<allowed_skill_name>",\n'
            '      "args": {"...": "..."},\n'
            '      "depends_on": [],\n'
            '      "condition": null,\n'
            '      "on_failure": "stop"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Rules:\n"
            "- Only use agents and their allowed skills listed below.\n"
            "- Use sequential depends_on when one step needs another step's output.\n"
            "- Reference prior step fields with ${step_id.answer} (for research_topic) "
            "or ${step_id.output} (for all other skills), and include that step_id in depends_on.\n"
            "- Use parallel steps (empty depends_on) only when tasks are independent.\n\n"
            "Available Agents:\n"
            + "\n".join(agent_lines)
            + "\n\nAvailable Skills:\n"
            + "\n".join(skill_lines)
        )

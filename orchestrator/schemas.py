"""Core schemas for orchestrator skills, agents, workflow plans, and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

StepStatus = Literal["ok", "failed", "skipped", "awaiting_approval"]
WorkflowStatus = Literal["ok", "partial", "failed"]
FailurePolicy = Literal["stop", "skip"]


@dataclass(frozen=True, slots=True)
class SkillSpec:
    name: str
    description: str
    input_hint: str
    handler: Callable[..., dict[str, Any]] = field(repr=False)
    requires_approval: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "input_hint": self.input_hint,
            "requires_approval": self.requires_approval,
        }


@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: str
    purpose: str
    system_instructions: str
    allowed_skills: tuple[str, ...]
    permission_level: str = "standard"

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "purpose": self.purpose,
            "allowed_skills": list(self.allowed_skills),
            "permission_level": self.permission_level,
        }


@dataclass(frozen=True, slots=True)
class WorkflowStep:
    step_id: str
    agent: str
    skill: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    condition: str | None = None
    on_failure: FailurePolicy = "stop"

    def to_dict(self) -> dict[str, object]:
        return {
            "step_id": self.step_id,
            "agent": self.agent,
            "skill": self.skill,
            "args": dict(self.args),
            "depends_on": list(self.depends_on),
            "condition": self.condition,
            "on_failure": self.on_failure,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowStep:
        if not isinstance(data, dict):
            raise ValueError("Workflow step must be a JSON object.")

        step_id = str(data.get("step_id", "")).strip()
        agent = str(data.get("agent", "")).strip()
        skill = str(data.get("skill", "")).strip()
        if not step_id or not agent or not skill:
            raise ValueError("Workflow step requires non-empty step_id, agent, and skill.")

        raw_args = data.get("args")
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            raise ValueError(f"Step '{step_id}' args must be an object.")

        raw_deps = data.get("depends_on") or []
        if not isinstance(raw_deps, list) or not all(isinstance(d, str) and d.strip() for d in raw_deps):
            raise ValueError(f"Step '{step_id}' depends_on must be a list of step IDs.")

        raw_condition = data.get("condition")
        condition = str(raw_condition).strip() if isinstance(raw_condition, str) and raw_condition.strip() else None

        raw_failure = str(data.get("on_failure", "stop")).strip().lower()
        if raw_failure not in ("stop", "skip"):
            raise ValueError(f"Step '{step_id}' has unsupported on_failure '{raw_failure}'.")
        on_failure: FailurePolicy = "skip" if raw_failure == "skip" else "stop"

        return cls(
            step_id=step_id,
            agent=agent,
            skill=skill,
            args=args,
            depends_on=tuple(d.strip() for d in raw_deps),
            condition=condition,
            on_failure=on_failure,
        )


@dataclass(frozen=True, slots=True)
class WorkflowPlan:
    intent: str
    goal: str
    steps: tuple[WorkflowStep, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent,
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowPlan:
        if not isinstance(data, dict):
            raise ValueError("Workflow plan must be a JSON object.")
        intent = str(data.get("intent", "")).strip() or "general"
        goal = str(data.get("goal", "")).strip()
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("Workflow plan must include a non-empty 'steps' list.")
        steps = tuple(WorkflowStep.from_dict(item) for item in raw_steps)
        return cls(intent=intent, goal=goal, steps=steps)


@dataclass(slots=True)
class StepResult:
    step_id: str
    agent: str
    skill: str
    status: StepStatus
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "step_id": self.step_id,
            "agent": self.agent,
            "skill": self.skill,
            "status": self.status,
            "output": dict(self.output),
            "error": self.error,
        }


@dataclass(slots=True)
class WorkflowResult:
    intent: str
    goal: str
    status: WorkflowStatus
    final_output: str
    steps: tuple[StepResult, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent,
            "goal": self.goal,
            "status": self.status,
            "final_output": self.final_output,
            "steps": [step.to_dict() for step in self.steps],
            "error": self.error,
        }

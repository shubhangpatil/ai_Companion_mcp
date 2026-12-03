"""DAG execution engine supporting sequential, parallel, and conditional workflows."""

from __future__ import annotations

import json
import re
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from orchestrator.registry import AgentRegistry, SkillRegistry
from orchestrator.schemas import (
    StepResult,
    WorkflowPlan,
    WorkflowResult,
    WorkflowStatus,
    WorkflowStep,
)
from skills._common import format_sections

_CONDITION_RE = re.compile(r"^([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)\s*(==|!=)\s*(.+)$")
_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)\}")
_EXACT_PLACEHOLDER_RE = re.compile(r"^\$\{([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)\}$")


def _parse_literal(raw: str) -> Any:
    token = raw.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    lowered = token.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(f"Unsupported literal '{token}' in step condition.") from exc


def parse_condition(condition: str) -> tuple[str, str, str, Any]:
    """Parse '<step_id>.<field_path> ==|!= <literal>' without eval."""
    match = _CONDITION_RE.match(condition.strip())
    if not match:
        raise ValueError(
            f"Invalid condition '{condition}'. Expected '<step_id>.<field> ==|!= <value>'."
        )
    step_id, field_path, operator, raw_literal = match.groups()
    return step_id, field_path, operator, _parse_literal(raw_literal)


def _lookup_step_field(result: StepResult, field_path: str) -> Any:
    parts = field_path.split(".")
    first = parts[0]

    if first == "status" and len(parts) == 1:
        return result.status
    if first == "error" and len(parts) == 1:
        return result.error
    if first == "skill" and len(parts) == 1:
        return result.skill
    if first == "agent" and len(parts) == 1:
        return result.agent

    if first == "output":
        if len(parts) == 1:
            if "output" in result.output:
                return result.output["output"]
            if "answer" in result.output:
                return result.output["answer"]
            return result.output
        parts = parts[1:]

    current: Any = result.output
    for key in parts:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            raise ValueError(
                f"Field '{field_path}' not found in output of step '{result.step_id}'."
            )
    return current


def _resolve_value(value: Any, results_by_id: dict[str, StepResult]) -> Any:
    if isinstance(value, str):
        exact = _EXACT_PLACEHOLDER_RE.match(value)
        if exact:
            ref_id, field_path = exact.groups()
            return _lookup_step_field(_require_ok_step(ref_id, results_by_id), field_path)

        def replace_match(match: re.Match[str]) -> str:
            ref_id, field_path = match.groups()
            resolved = _lookup_step_field(_require_ok_step(ref_id, results_by_id), field_path)
            if isinstance(resolved, (dict, list)):
                return json.dumps(resolved)
            return str(resolved)

        return _PLACEHOLDER_RE.sub(replace_match, value)

    if isinstance(value, list):
        return [_resolve_value(item, results_by_id) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_value(v, results_by_id) for k, v in value.items()}
    return value


def _require_ok_step(step_id: str, results_by_id: dict[str, StepResult]) -> StepResult:
    if step_id not in results_by_id:
        raise ValueError(f"Referenced step '{step_id}' has not completed.")
    result = results_by_id[step_id]
    if result.status != "ok":
        raise ValueError(
            f"Referenced step '{step_id}' did not succeed (status={result.status})."
        )
    return result


def _extract_primary_text(output: dict[str, Any]) -> str:
    for key in ("answer", "output"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if output:
        return json.dumps(output, indent=2)
    return ""


class ExecutionEngine:
    """Executes validated WorkflowPlan DAGs with parallel branches, conditions, and retries."""

    def __init__(
        self,
        skill_registry: SkillRegistry,
        agent_registry: AgentRegistry,
        *,
        max_workers: int = 3,
        max_retries: int = 1,
    ) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be > 0.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.skill_registry = skill_registry
        self.agent_registry = agent_registry
        self.max_workers = max_workers
        self.max_retries = max_retries

    def execute(self, plan: WorkflowPlan) -> WorkflowResult:
        results_by_id: dict[str, StepResult] = {}
        pending: dict[str, WorkflowStep] = {step.step_id: step for step in plan.steps}
        running: dict[Future[StepResult], WorkflowStep] = {}
        halted = False
        fatal_error: str | None = None

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            while pending or running:
                if not halted:
                    ready = [
                        step
                        for step in pending.values()
                        if all(dep in results_by_id for dep in step.depends_on)
                    ]
                    for step in ready:
                        del pending[step.step_id]
                        should_run, skip_reason = self._should_run(step, results_by_id)
                        if not should_run:
                            results_by_id[step.step_id] = StepResult(
                                step_id=step.step_id,
                                agent=step.agent,
                                skill=step.skill,
                                status="skipped",
                                error=skip_reason,
                            )
                            continue
                        future = executor.submit(self._run_step, step, dict(results_by_id))
                        running[future] = step

                if not running:
                    if pending and not halted:
                        # No running tasks and none ready means unsatisfied/cyclic dependencies.
                        fatal_error = "Workflow stalled due to unresolved step dependencies."
                    break

                done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
                for future in done:
                    step = running.pop(future)
                    result = future.result()
                    results_by_id[step.step_id] = result
                    if result.status == "failed" and step.on_failure == "stop":
                        halted = True
                        if fatal_error is None:
                            fatal_error = result.error

        if halted:
            for step_id, step in list(pending.items()):
                results_by_id[step_id] = StepResult(
                    step_id=step.step_id,
                    agent=step.agent,
                    skill=step.skill,
                    status="skipped",
                    error="Skipped because an earlier required step failed.",
                )

        ordered_results = tuple(results_by_id[step.step_id] for step in plan.steps if step.step_id in results_by_id)
        status = self._compute_workflow_status(ordered_results, halted=halted, fatal_error=fatal_error)
        final_output = self._synthesize_output(plan, ordered_results)

        return WorkflowResult(
            intent=plan.intent,
            goal=plan.goal,
            status=status,
            final_output=final_output,
            steps=ordered_results,
            error=fatal_error,
        )

    def _should_run(
        self,
        step: WorkflowStep,
        results_by_id: dict[str, StepResult],
    ) -> tuple[bool, str | None]:
        if step.condition is not None:
            ref_id, field_path, operator, expected = parse_condition(step.condition)
            if ref_id not in results_by_id:
                return False, f"Condition step '{ref_id}' has not run."
            try:
                actual = _lookup_step_field(results_by_id[ref_id], field_path)
            except ValueError as exc:
                return False, str(exc)
            passed = (actual == expected) if operator == "==" else (actual != expected)
            if not passed:
                return False, f"Condition not met: {step.condition}"
            return True, None

        for dep in step.depends_on:
            dep_result = results_by_id[dep]
            if dep_result.status != "ok":
                return False, f"Dependency '{dep}' did not succeed (status={dep_result.status})."
        return True, None

    def _run_step(
        self,
        step: WorkflowStep,
        results_by_id: dict[str, StepResult],
    ) -> StepResult:
        try:
            spec = self.agent_registry.authorize_skill(
                step.agent, step.skill, self.skill_registry
            )
            resolved_args = _resolve_value(step.args, results_by_id)
            if not isinstance(resolved_args, dict):
                raise ValueError(f"Resolved args for step '{step.step_id}' must be a dict.")
        except (PermissionError, ValueError) as exc:
            return StepResult(
                step_id=step.step_id,
                agent=step.agent,
                skill=step.skill,
                status="failed",
                error=str(exc),
            )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                output = self.skill_registry.invoke(spec.name, resolved_args)
                return StepResult(
                    step_id=step.step_id,
                    agent=step.agent,
                    skill=step.skill,
                    status="ok",
                    output=output,
                )
            except RuntimeError as exc:
                # Only retry transient runtime/LLM failures, not validation or file errors.
                last_exc = exc
                if attempt >= self.max_retries:
                    break
            except (ValueError, FileNotFoundError, PermissionError) as exc:
                last_exc = exc
                break
            except Exception as exc:
                last_exc = exc
                break

        return StepResult(
            step_id=step.step_id,
            agent=step.agent,
            skill=step.skill,
            status="failed",
            error=str(last_exc) if last_exc is not None else "Step failed.",
        )

    @staticmethod
    def _compute_workflow_status(
        results: tuple[StepResult, ...],
        *,
        halted: bool,
        fatal_error: str | None,
    ) -> WorkflowStatus:
        ok_count = sum(1 for r in results if r.status == "ok")
        failed_count = sum(1 for r in results if r.status == "failed")
        if halted or fatal_error is not None or (ok_count == 0 and failed_count > 0):
            return "failed" if ok_count == 0 else "partial"
        if failed_count > 0:
            return "partial"
        return "ok"

    @staticmethod
    def _synthesize_output(
        plan: WorkflowPlan,
        results: tuple[StepResult, ...],
    ) -> str:
        ok_results = [r for r in results if r.status == "ok"]
        if not ok_results:
            return ""

        depended_on = {dep for step in plan.steps for dep in step.depends_on}
        terminal_ok = [r for r in ok_results if r.step_id not in depended_on]
        chosen = terminal_ok or [ok_results[-1]]

        if len(chosen) == 1:
            return _extract_primary_text(chosen[0].output)

        sections = [
            (f"{res.step_id} ({res.skill})", _extract_primary_text(res.output))
            for res in chosen
        ]
        return format_sections(sections)

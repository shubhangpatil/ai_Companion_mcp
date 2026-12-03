"""Unit tests for orchestrator schemas, registries, and Maestro wiring."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from config.settings import MCPServerConfig
from orchestrator.maestro import Maestro
from orchestrator.registry import AgentRegistry, SkillRegistry
from orchestrator.schemas import AgentSpec, SkillSpec, WorkflowPlan


class _StubLLM:
    def __init__(self, response: str = "Mock output") -> None:
        self.response = response

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return self.response


class TestSchemasAndRegistries(unittest.TestCase):
    def test_workflow_plan_round_trip_and_validation(self) -> None:
        raw = {
            "intent": "research_and_requirements",
            "goal": "Prepare auth spec",
            "steps": [
                {
                    "step_id": "step_1",
                    "agent": "research_agent",
                    "skill": "research_topic",
                    "args": {"query": "SSO auth"},
                },
                {
                    "step_id": "step_2",
                    "agent": "requirements_agent",
                    "skill": "agile_requirements",
                    "args": {"notes": "${step_1.answer}"},
                    "depends_on": ["step_1"],
                    "condition": "step_1.status == 'ok'",
                    "on_failure": "skip",
                },
            ],
        }
        plan = WorkflowPlan.from_dict(raw)
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[1].depends_on, ("step_1",))
        self.assertEqual(plan.steps[1].on_failure, "skip")
        self.assertEqual(WorkflowPlan.from_dict(plan.to_dict()), plan)

        with self.assertRaises(ValueError):
            WorkflowPlan.from_dict({"intent": "x", "steps": []})
        with self.assertRaises(ValueError):
            WorkflowPlan.from_dict(
                {"steps": [{"step_id": "s1", "agent": "a", "skill": "b", "on_failure": "retry_forever"}]}
            )

    def test_registries_enforce_uniqueness_and_agent_authorization(self) -> None:
        skills = SkillRegistry()
        spec = SkillSpec(
            name="echo",
            description="Echo text",
            input_hint="text (str)",
            handler=lambda text: {"echo": text},
        )
        skills.register(spec)
        with self.assertRaises(ValueError):
            skills.register(spec)

        agents = AgentRegistry()
        agent = AgentSpec(
            name="reader",
            purpose="Read-only agent",
            system_instructions="Read only",
            allowed_skills=("echo",),
        )
        agents.register(agent)
        with self.assertRaises(ValueError):
            agents.register(agent)

        self.assertEqual(agents.authorize_skill("reader", "echo", skills).name, "echo")
        self.assertEqual(skills.invoke("echo", {"text": "hi"}), {"echo": "hi"})

        with self.assertRaises(ValueError):
            skills.invoke("echo", {"wrong_arg": 1})

        skills.register(
            SkillSpec(
                name="write_code",
                description="Write code",
                input_hint="code (str)",
                handler=lambda code: {"code": code},
            )
        )
        with self.assertRaises(PermissionError):
            agents.authorize_skill("reader", "write_code", skills)

    def test_maestro_wires_default_registries_and_invokes_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "auth.md").write_text("OAuth2 PKCE is standard.", encoding="utf-8")
            maestro = Maestro(
                config=MCPServerConfig(workspace_dir=ws, knowledge_dirs=(ws,)),
                llm=_StubLLM("Requirements ready"),
            )

            skill_names = [s["name"] for s in maestro.list_skills()["skills"]]
            self.assertEqual(
                skill_names,
                [
                    "research_topic",
                    "meeting_assistant",
                    "project_update",
                    "agile_requirements",
                    "agile_user_stories",
                    "agile_sprint_planning",
                    "agile_code_review",
                ],
            )
            agent_names = [a["name"] for a in maestro.list_agents()]
            self.assertEqual(
                agent_names,
                ["research_agent", "requirements_agent", "agile_agent", "quality_agent"],
            )

            authorized = maestro.agent_registry.authorize_skill(
                "research_agent", "research_topic", maestro.skill_registry
            )
            out = maestro.skill_registry.invoke(authorized.name, {"query": "PKCE"})
            self.assertTrue(out["used_local_context"])

            with self.assertRaises(PermissionError):
                maestro.agent_registry.authorize_skill(
                    "research_agent", "agile_code_review", maestro.skill_registry
                )


class _RecordingLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls.append((prompt, system_prompt))
        return self._responses.pop(0)


class TestTaskPlanner(unittest.TestCase):
    def test_plans_multi_step_research_to_requirements_workflow(self) -> None:
        planned = {
            "intent": "research_and_requirements",
            "goal": "Investigate auth options and write requirements",
            "steps": [
                {
                    "step_id": "step_1",
                    "agent": "research_agent",
                    "skill": "research_topic",
                    "args": {"query": "authentication architecture"},
                },
                {
                    "step_id": "step_2",
                    "agent": "requirements_agent",
                    "skill": "agile_requirements",
                    "args": {"notes": "${step_1.answer}"},
                    "depends_on": ["step_1"],
                },
            ],
        }
        llm = _RecordingLLM([json.dumps(planned)])
        maestro = Maestro(llm=llm)

        plan = maestro.plan(
            "Research auth architecture and prepare requirements",
            context_summary="Internal web portal",
        )

        self.assertEqual(plan.intent, "research_and_requirements")
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[1].depends_on, ("step_1",))
        self.assertIn("research_agent", llm.calls[0][1] or "")
        self.assertIn("Internal web portal", llm.calls[0][0])

    def test_rejects_unauthorized_cycle_missing_dep_and_over_limit_plans(self) -> None:
        bad_cases: list[tuple[dict[str, object], type[Exception]]] = [
            (
                {
                    "intent": "bad_authz",
                    "steps": [
                        {
                            "step_id": "s1",
                            "agent": "research_agent",
                            "skill": "agile_code_review",
                            "args": {"diff": "x"},
                        }
                    ],
                },
                PermissionError,
            ),
            (
                {
                    "intent": "cycle",
                    "steps": [
                        {
                            "step_id": "s1",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "a"},
                            "depends_on": ["s2"],
                        },
                        {
                            "step_id": "s2",
                            "agent": "requirements_agent",
                            "skill": "agile_requirements",
                            "args": {"notes": "b"},
                            "depends_on": ["s1"],
                        },
                    ],
                },
                ValueError,
            ),
            (
                {
                    "intent": "missing_dep_for_ref",
                    "steps": [
                        {
                            "step_id": "s1",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "a"},
                        },
                        {
                            "step_id": "s2",
                            "agent": "requirements_agent",
                            "skill": "agile_requirements",
                            "args": {"notes": "${s1.answer}"},
                        },
                    ],
                },
                ValueError,
            ),
            (
                {
                    "intent": "dup",
                    "steps": [
                        {
                            "step_id": "s1",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "a"},
                        },
                        {
                            "step_id": "s1",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "b"},
                        },
                    ],
                },
                ValueError,
            ),
        ]

        for payload, exc_type in bad_cases:
            maestro = Maestro(llm=_RecordingLLM([json.dumps(payload)]))
            with self.assertRaises(exc_type):
                maestro.plan("Do task")

        too_many = {
            "intent": "many",
            "steps": [
                {
                    "step_id": f"s{i}",
                    "agent": "research_agent",
                    "skill": "research_topic",
                    "args": {"query": f"q{i}"},
                }
                for i in range(3)
            ],
        }
        maestro = Maestro(llm=_RecordingLLM([json.dumps(too_many)]))
        with self.assertRaises(ValueError):
            maestro.plan("Do many", max_steps=2)


class _ScriptedWorkflowLLM:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls.append((prompt, system_prompt))
        return self._handler(prompt, system_prompt, len(self.calls))


class TestExecutionEngine(unittest.TestCase):
    def test_maestro_handle_runs_research_to_requirements_and_plan_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "auth.md").write_text("Use OAuth2 PKCE with short-lived tokens.", encoding="utf-8")

            plan_json = json.dumps(
                {
                    "intent": "research_and_requirements",
                    "goal": "Research auth and produce SRS",
                    "steps": [
                        {
                            "step_id": "step_1",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "OAuth2 PKCE"},
                        },
                        {
                            "step_id": "step_2",
                            "agent": "requirements_agent",
                            "skill": "agile_requirements",
                            "args": {"notes": "${step_1.answer}"},
                            "depends_on": ["step_1"],
                        },
                    ],
                }
            )

            def fake_llm(prompt: str, system_prompt: str | None, call_idx: int) -> str:
                if "workflow planner" in (system_prompt or ""):
                    return plan_json
                if "research assistant" in (system_prompt or ""):
                    return "Findings: Adopt OAuth2 PKCE."
                return "FR-1: Enforce OAuth2 PKCE login."

            maestro = Maestro(
                config=MCPServerConfig(workspace_dir=ws, knowledge_dirs=(ws,)),
                llm=_ScriptedWorkflowLLM(fake_llm),
            )

            planned_only = maestro.handle("Research auth options", plan_only=True)
            self.assertEqual(planned_only["status"], "planned")
            self.assertEqual(len(planned_only["plan"]["steps"]), 2)

            result = maestro.handle("Research auth options and draft requirements")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["final_output"], "FR-1: Enforce OAuth2 PKCE login.")
            self.assertEqual([s["status"] for s in result["steps"]], ["ok", "ok"])
            self.assertIn("Findings: Adopt OAuth2 PKCE.", maestro.llm.calls[-1][0])

    def test_parallel_branches_conditional_skip_and_transient_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "notes.md").write_text("Architecture uses FastMCP.", encoding="utf-8")

            attempts = {"step_2": 0}

            def flaky_llm(prompt: str, system_prompt: str | None, call_idx: int) -> str:
                if "Research Question\nsecurity" in prompt:
                    attempts["step_2"] += 1
                    if attempts["step_2"] == 1:
                        raise RuntimeError("Transient Ollama timeout")
                    return "Security findings"
                if "Research Question\nFastMCP" in prompt:
                    return "Tech findings"
                return f"Combined: {prompt[:40]}"

            maestro = Maestro(
                config=MCPServerConfig(workspace_dir=ws, knowledge_dirs=(ws,)),
                llm=_ScriptedWorkflowLLM(flaky_llm),
            )
            plan = WorkflowPlan.from_dict(
                {
                    "intent": "parallel_research",
                    "goal": "Run two research steps and synthesize",
                    "steps": [
                        {
                            "step_id": "tech",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "FastMCP"},
                        },
                        {
                            "step_id": "sec",
                            "agent": "research_agent",
                            "skill": "research_topic",
                            "args": {"query": "security"},
                        },
                        {
                            "step_id": "req",
                            "agent": "requirements_agent",
                            "skill": "agile_requirements",
                            "args": {"notes": "${tech.answer}\n${sec.answer}"},
                            "depends_on": ["tech", "sec"],
                            "condition": "tech.output.used_local_context == true",
                        },
                        {
                            "step_id": "skipped_branch",
                            "agent": "requirements_agent",
                            "skill": "agile_user_stories",
                            "args": {"requirements": "${req.output}"},
                            "depends_on": ["req"],
                            "condition": "tech.output.used_local_context == false",
                        },
                    ],
                }
            )

            result = maestro.execute(plan)
            self.assertEqual(result.status, "ok")
            statuses = {s.step_id: s.status for s in result.steps}
            self.assertEqual(
                statuses,
                {"tech": "ok", "sec": "ok", "req": "ok", "skipped_branch": "skipped"},
            )
            self.assertEqual(attempts["step_2"], 2)

    def test_failure_policies_stop_vs_skip_and_invalid_condition_rejected(self) -> None:
        maestro = Maestro(llm=_StubLLM("ok"))

        bad_cond_plan = WorkflowPlan.from_dict(
            {
                "intent": "bad_cond",
                "steps": [
                    {
                        "step_id": "s1",
                        "agent": "requirements_agent",
                        "skill": "agile_requirements",
                        "args": {"notes": "valid"},
                        "condition": "__import__('os').system('echo pwn') == 0",
                    }
                ],
            }
        )
        with self.assertRaises(ValueError):
            maestro.execute(bad_cond_plan)

        stop_plan = WorkflowPlan.from_dict(
            {
                "intent": "stop_on_error",
                "steps": [
                    {
                        "step_id": "s1",
                        "agent": "requirements_agent",
                        "skill": "agile_requirements",
                        "args": {"notes": "   "},
                        "on_failure": "stop",
                    },
                    {
                        "step_id": "s2",
                        "agent": "requirements_agent",
                        "skill": "agile_user_stories",
                        "args": {"requirements": "${s1.output}"},
                        "depends_on": ["s1"],
                    },
                ],
            }
        )
        stop_result = maestro.execute(stop_plan)
        self.assertEqual(stop_result.status, "failed")
        self.assertEqual([s.status for s in stop_result.steps], ["failed", "skipped"])

        skip_plan = WorkflowPlan.from_dict(
            {
                "intent": "skip_branch",
                "steps": [
                    {
                        "step_id": "bad",
                        "agent": "requirements_agent",
                        "skill": "agile_requirements",
                        "args": {"notes": "   "},
                        "on_failure": "skip",
                    },
                    {
                        "step_id": "good",
                        "agent": "requirements_agent",
                        "skill": "agile_requirements",
                        "args": {"notes": "Need audit logs"},
                    },
                ],
            }
        )
        skip_result = maestro.execute(skip_plan)
        self.assertEqual(skip_result.status, "partial")
        self.assertEqual({s.step_id: s.status for s in skip_result.steps}, {"bad": "failed", "good": "ok"})
        self.assertEqual(skip_result.final_output, "ok")


if __name__ == "__main__":
    unittest.main()

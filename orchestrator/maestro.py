"""Maestro orchestrator coordinating skills, LLM calls, and security checks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from config.settings import MCPServerConfig
from llm.local_llm import build_default_llm
from orchestrator.engine import ExecutionEngine
from orchestrator.planner import TaskPlanner
from orchestrator.registry import build_default_registries
from orchestrator.schemas import WorkflowPlan, WorkflowResult
from skills._common import LocalLLMClient
from skills.agile.code_review import CodeReviewSkill
from skills.agile.requirements import RequirementsSkill
from skills.agile.sprint_planning import SprintPlanningSkill
from skills.agile.user_stories import UserStoriesSkill
from skills.meetings.skill import MeetingsSkill
from skills.project_updates.skill import ProjectUpdatesSkill
from skills.research.skill import ResearchSkill


class Maestro:
    """Thin orchestrator wiring configuration, LLM client, and companion skills."""

    def __init__(
        self,
        config: MCPServerConfig | None = None,
        llm: LocalLLMClient | None = None,
    ) -> None:
        self.config = config or MCPServerConfig.from_env()
        self.llm = llm or build_default_llm(self.config)
        self.workspace_dir = self.config.workspace_dir.resolve()
        self.knowledge_dirs: tuple[Path, ...] = tuple(
            self.config.knowledge_dirs or (self.workspace_dir,)
        )

        self.research_skill = ResearchSkill(llm=self.llm, knowledge_dirs=self.knowledge_dirs)
        self.meetings_skill = MeetingsSkill(llm=self.llm, allowed_dir=self.workspace_dir)
        self.project_updates_skill = ProjectUpdatesSkill(
            llm=self.llm, allowed_dir=self.workspace_dir
        )
        self.requirements_skill = RequirementsSkill(llm=self.llm)
        self.user_stories_skill = UserStoriesSkill(llm=self.llm)
        self.sprint_planning_skill = SprintPlanningSkill(llm=self.llm)
        self.code_review_skill = CodeReviewSkill(llm=self.llm)

        self.skill_registry, self.agent_registry = build_default_registries(self)
        self.planner = TaskPlanner(
            llm=self.llm,
            skill_registry=self.skill_registry,
            agent_registry=self.agent_registry,
        )
        self.engine = ExecutionEngine(
            skill_registry=self.skill_registry,
            agent_registry=self.agent_registry,
        )

    def plan(
        self,
        request: str,
        *,
        context_summary: str = "",
        max_steps: int | None = None,
    ) -> WorkflowPlan:
        return self.planner.plan(
            request,
            context_summary=context_summary,
            max_steps=max_steps,
        )

    def execute(self, plan: WorkflowPlan) -> WorkflowResult:
        self.planner.validate_plan(plan)
        return self.engine.execute(plan)

    def handle(
        self,
        request: str,
        *,
        context_summary: str = "",
        max_steps: int | None = None,
        plan_only: bool = False,
    ) -> dict[str, object]:
        plan = self.plan(
            request,
            context_summary=context_summary,
            max_steps=max_steps,
        )
        if plan_only:
            return {
                "status": "planned",
                "plan": plan.to_dict(),
            }
        result = self.execute(plan)
        payload = result.to_dict()
        payload["plan"] = plan.to_dict()
        return payload

    def list_skills(self) -> dict[str, object]:
        return {
            "skills": [
                {"name": spec.name, "description": spec.description}
                for spec in self.skill_registry.list_specs()
            ],
            "workspace_dir": str(self.workspace_dir),
            "knowledge_dirs": [str(path) for path in self.knowledge_dirs],
            "llm_model": self.config.llm_model,
        }

    def list_agents(self) -> list[dict[str, object]]:
        return [agent.to_dict() for agent in self.agent_registry.list_specs()]

    def research_topic(
        self,
        query: str,
        *,
        max_sources: int = 5,
        max_chars_per_source: int = 1500,
        extra_context: str = "",
    ) -> dict[str, object]:
        return self.research_skill.run(
            query,
            max_sources=max_sources,
            max_chars_per_source=max_chars_per_source,
            extra_context=extra_context,
        ).to_dict()

    def meeting_assistant(
        self,
        notes: str = "",
        *,
        mode: str = "summarize",
        transcript_path: str | None = None,
        title: str = "",
        attendees: Sequence[str] | None = None,
        meeting_date: str = "",
    ) -> dict[str, object]:
        return self.meetings_skill.run(
            notes,
            mode=mode,
            transcript_path=transcript_path,
            title=title,
            attendees=attendees,
            meeting_date=meeting_date,
        ).to_dict()

    def project_update(
        self,
        updates: str = "",
        *,
        audience: str = "team",
        project_name: str = "",
        period: str = "",
        blockers: str = "",
        next_steps: str = "",
        source_files: Sequence[str] | None = None,
        include_git_log: bool = False,
        commit_limit: int = 15,
    ) -> dict[str, object]:
        return self.project_updates_skill.run(
            updates,
            audience=audience,
            project_name=project_name,
            period=period,
            blockers=blockers,
            next_steps=next_steps,
            source_files=source_files,
            repo_dir=self.workspace_dir,
            include_git_log=include_git_log,
            commit_limit=commit_limit,
        ).to_dict()

    def agile_requirements(
        self,
        notes: str,
        *,
        project_context: str = "",
        constraints: str = "",
    ) -> dict[str, object]:
        return self.requirements_skill.run(
            notes,
            project_context=project_context,
            constraints=constraints,
        ).to_dict()

    def agile_user_stories(
        self,
        requirements: str,
        *,
        persona: str = "",
        definition_of_done: str = "",
    ) -> dict[str, object]:
        return self.user_stories_skill.run(
            requirements,
            persona=persona,
            definition_of_done=definition_of_done,
        ).to_dict()

    def agile_sprint_planning(
        self,
        backlog: str,
        *,
        team_capacity_points: int | None = None,
        sprint_days: int = 10,
        sprint_goal: str = "",
        team_notes: str = "",
    ) -> dict[str, object]:
        return self.sprint_planning_skill.run(
            backlog,
            team_capacity_points=team_capacity_points,
            sprint_days=sprint_days,
            sprint_goal=sprint_goal,
            team_notes=team_notes,
        ).to_dict()

    def agile_code_review(
        self,
        diff: str = "",
        *,
        file_paths: Sequence[str] | None = None,
        base_ref: str | None = None,
        focus: str = "",
    ) -> dict[str, object]:
        return self.code_review_skill.run(
            diff,
            file_paths=file_paths,
            repo_dir=self.workspace_dir,
            base_ref=base_ref,
            focus=focus,
        ).to_dict()

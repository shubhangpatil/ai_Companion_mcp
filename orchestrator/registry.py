"""Skill and agent registries for the Maestro orchestrator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from orchestrator.schemas import AgentSpec, SkillSpec

if TYPE_CHECKING:
    from orchestrator.maestro import Maestro


class SkillRegistry:
    """Catalog of registered companion skills and their invocation handlers."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        name = spec.name.strip()
        if not name:
            raise ValueError("Skill name must not be empty.")
        if name in self._skills:
            raise ValueError(f"Skill '{name}' is already registered.")
        self._skills[name] = spec

    def has(self, name: str) -> bool:
        return name in self._skills

    def get(self, name: str) -> SkillSpec:
        if name not in self._skills:
            raise ValueError(f"Unknown skill '{name}'.")
        return self._skills[name]

    def list_specs(self) -> list[SkillSpec]:
        return list(self._skills.values())

    def invoke(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self.get(name)
        kwargs = dict(args or {})
        try:
            return spec.handler(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Invalid arguments for skill '{name}': {exc}") from exc


class AgentRegistry:
    """Catalog of specialized agents and their authorized skills."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec) -> None:
        name = spec.name.strip()
        if not name:
            raise ValueError("Agent name must not be empty.")
        if name in self._agents:
            raise ValueError(f"Agent '{name}' is already registered.")
        self._agents[name] = spec

    def has(self, name: str) -> bool:
        return name in self._agents

    def get(self, name: str) -> AgentSpec:
        if name not in self._agents:
            raise ValueError(f"Unknown agent '{name}'.")
        return self._agents[name]

    def list_specs(self) -> list[AgentSpec]:
        return list(self._agents.values())

    def authorize_skill(
        self,
        agent_name: str,
        skill_name: str,
        skills: SkillRegistry,
    ) -> SkillSpec:
        agent = self.get(agent_name)
        skill = skills.get(skill_name)
        if skill.name not in agent.allowed_skills:
            raise PermissionError(
                f"Agent '{agent_name}' is not authorized to use skill '{skill_name}'."
            )
        return skill


def build_default_registries(maestro: Maestro) -> tuple[SkillRegistry, AgentRegistry]:
    """Create the default skill and agent registries backed by Maestro's skills."""
    skills = SkillRegistry()
    for spec in (
        SkillSpec(
            name="research_topic",
            description=maestro.research_skill.description,
            input_hint="query (str, required), max_sources (int), max_chars_per_source (int), extra_context (str)",
            handler=maestro.research_topic,
        ),
        SkillSpec(
            name="meeting_assistant",
            description=maestro.meetings_skill.description,
            input_hint="notes (str), mode ('summarize'|'action_items'|'follow_up'|'agenda'), transcript_path (str), title (str), attendees (list[str]), meeting_date (str)",
            handler=maestro.meeting_assistant,
        ),
        SkillSpec(
            name="project_update",
            description=maestro.project_updates_skill.description,
            input_hint="updates (str), audience ('executive'|'team'|'stakeholder'|'changelog'), project_name (str), period (str), blockers (str), next_steps (str), source_files (list[str]), include_git_log (bool)",
            handler=maestro.project_update,
        ),
        SkillSpec(
            name=maestro.requirements_skill.name,
            description=maestro.requirements_skill.description,
            input_hint="notes (str, required), project_context (str), constraints (str)",
            handler=maestro.agile_requirements,
        ),
        SkillSpec(
            name=maestro.user_stories_skill.name,
            description=maestro.user_stories_skill.description,
            input_hint="requirements (str, required), persona (str), definition_of_done (str)",
            handler=maestro.agile_user_stories,
        ),
        SkillSpec(
            name=maestro.sprint_planning_skill.name,
            description=maestro.sprint_planning_skill.description,
            input_hint="backlog (str, required), team_capacity_points (int), sprint_days (int), sprint_goal (str), team_notes (str)",
            handler=maestro.agile_sprint_planning,
        ),
        SkillSpec(
            name=maestro.code_review_skill.name,
            description=maestro.code_review_skill.description,
            input_hint="diff (str), file_paths (list[str]), base_ref (str), focus (str)",
            handler=maestro.agile_code_review,
        ),
    ):
        skills.register(spec)

    agents = AgentRegistry()
    for agent in (
        AgentSpec(
            name="research_agent",
            purpose="Investigate questions using local knowledge documents and synthesize findings.",
            system_instructions="Gather factual evidence from local sources and flag gaps.",
            allowed_skills=("research_topic",),
            permission_level="read_only",
        ),
        AgentSpec(
            name="requirements_agent",
            purpose="Convert stakeholder notes or research into testable requirements and user stories.",
            system_instructions="Produce structured FR/NFR specifications and INVEST stories.",
            allowed_skills=("agile_requirements", "agile_user_stories"),
            permission_level="draft",
        ),
        AgentSpec(
            name="agile_agent",
            purpose="Coordinate sprint planning, meeting summaries, and project status updates.",
            system_instructions="Organize plans, action items, and status updates strictly from inputs.",
            allowed_skills=("agile_sprint_planning", "project_update", "meeting_assistant"),
            permission_level="draft",
        ),
        AgentSpec(
            name="quality_agent",
            purpose="Review code diffs and workspace files for bugs, security risks, and missing tests.",
            system_instructions="Prioritize correctness, security, and concrete test gaps.",
            allowed_skills=("agile_code_review",),
            permission_level="read_only",
        ),
    ):
        for skill_name in agent.allowed_skills:
            skills.get(skill_name)
        agents.register(agent)

    return skills, agents

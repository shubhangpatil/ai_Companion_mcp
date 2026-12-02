from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence, cast

import httpx
from mcp.server.fastmcp import FastMCP

from skills._common import LocalLLMClient
from skills.agile.code_review import CodeReviewSkill
from skills.agile.requirements import RequirementsSkill
from skills.agile.sprint_planning import SprintPlanningSkill
from skills.agile.user_stories import UserStoriesSkill
from skills.meetings.skill import MeetingsSkill
from skills.project_updates.skill import ProjectUpdatesSkill
from skills.research.skill import ResearchSkill

TransportType = Literal["stdio", "sse", "streamable-http"]
LogLevelType = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
VALID_LOG_LEVELS: tuple[LogLevelType, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _parse_log_level(raw_level: str) -> LogLevelType:
    normalized = raw_level.strip().upper()
    if normalized in VALID_LOG_LEVELS:
        return cast(LogLevelType, normalized)
    return "INFO"


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    transport: TransportType = "stdio"
    log_level: LogLevelType = "INFO"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3"
    llm_timeout_seconds: float = 120.0
    workspace_dir: Path = Path.cwd()
    knowledge_dirs: tuple[Path, ...] = ()

    @classmethod
    def from_env(cls) -> MCPServerConfig:
        workspace = Path(os.getenv("WORKSPACE_DIR", str(Path.cwd()))).resolve()
        raw_knowledge = os.getenv("KNOWLEDGE_DIRS", "")
        if raw_knowledge.strip():
            knowledge_dirs = tuple(
                Path(item.strip()).resolve()
                for item in raw_knowledge.split(os.pathsep)
                if item.strip()
            )
        else:
            default_docs = workspace / "docs"
            knowledge_dirs = (default_docs,) if default_docs.is_dir() else (workspace,)

        raw_transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
        transport: TransportType = (
            raw_transport
            if raw_transport in ("stdio", "sse", "streamable-http")
            else "stdio"
        )

        return cls(
            host=os.getenv("MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("MCP_PORT", "8000")),
            transport=transport,
            log_level=_parse_log_level(os.getenv("LOG_LEVEL", "INFO")),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "llama3"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
            workspace_dir=workspace,
            knowledge_dirs=knowledge_dirs,
        )


class OllamaHTTPClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Local LLM request to {self.base_url} failed: {exc}"
            ) from exc

        data = response.json()
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(data.get("response"), str):
            return data["response"]
        raise RuntimeError("Unexpected response format from local LLM endpoint.")


def build_default_llm(config: MCPServerConfig) -> LocalLLMClient:
    return OllamaHTTPClient(
        base_url=config.llm_base_url,
        model=config.llm_model,
        timeout_seconds=config.llm_timeout_seconds,
    )


def create_mcp_server(
    config: MCPServerConfig | None = None,
    llm: LocalLLMClient | None = None,
) -> FastMCP:
    cfg = config or MCPServerConfig.from_env()
    llm_client = llm or build_default_llm(cfg)
    workspace_root = cfg.workspace_dir.resolve()
    knowledge_roots: Sequence[Path] = cfg.knowledge_dirs or (workspace_root,)

    research_skill = ResearchSkill(llm=llm_client, knowledge_dirs=knowledge_roots)
    meetings_skill = MeetingsSkill(llm=llm_client, allowed_dir=workspace_root)
    project_updates_skill = ProjectUpdatesSkill(llm=llm_client, allowed_dir=workspace_root)
    requirements_skill = RequirementsSkill(llm=llm_client)
    user_stories_skill = UserStoriesSkill(llm=llm_client)
    sprint_planning_skill = SprintPlanningSkill(llm=llm_client)
    code_review_skill = CodeReviewSkill(llm=llm_client)

    mcp = FastMCP(
        name="company-ai-companion",
        instructions=(
            "Local company AI companion MCP server providing research, meetings, "
            "project updates, and agile delivery skills."
        ),
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level,
    )

    @mcp.tool()
    def list_skills() -> dict[str, object]:
        """List available companion skills and configured local workspace paths."""
        return {
            "skills": [
                {"name": research_skill.name, "description": research_skill.description},
                {"name": meetings_skill.name, "description": meetings_skill.description},
                {"name": project_updates_skill.name, "description": project_updates_skill.description},
                {"name": requirements_skill.name, "description": requirements_skill.description},
                {"name": user_stories_skill.name, "description": user_stories_skill.description},
                {"name": sprint_planning_skill.name, "description": sprint_planning_skill.description},
                {"name": code_review_skill.name, "description": code_review_skill.description},
            ],
            "workspace_dir": str(workspace_root),
            "knowledge_dirs": [str(path) for path in knowledge_roots],
            "llm_model": cfg.llm_model,
        }

    @mcp.tool()
    def research_topic(
        query: str,
        max_sources: int = 5,
        max_chars_per_source: int = 1500,
        extra_context: str = "",
    ) -> dict[str, object]:
        """Research a question using local documents and the local LLM."""
        return research_skill.run(
            query,
            max_sources=max_sources,
            max_chars_per_source=max_chars_per_source,
            extra_context=extra_context,
        ).to_dict()

    @mcp.tool()
    def meeting_assistant(
        notes: str = "",
        mode: str = "summarize",
        transcript_path: str | None = None,
        title: str = "",
        attendees: list[str] | None = None,
        meeting_date: str = "",
    ) -> dict[str, object]:
        """Summarize notes, extract action items, draft follow-ups, or create agendas."""
        return meetings_skill.run(
            notes,
            mode=mode,
            transcript_path=transcript_path,
            title=title,
            attendees=attendees,
            meeting_date=meeting_date,
        ).to_dict()

    @mcp.tool()
    def project_update(
        updates: str = "",
        audience: str = "team",
        project_name: str = "",
        period: str = "",
        blockers: str = "",
        next_steps: str = "",
        source_files: list[str] | None = None,
        include_git_log: bool = False,
        commit_limit: int = 15,
    ) -> dict[str, object]:
        """Generate executive, team, stakeholder, or changelog project updates."""
        return project_updates_skill.run(
            updates,
            audience=audience,
            project_name=project_name,
            period=period,
            blockers=blockers,
            next_steps=next_steps,
            source_files=source_files,
            repo_dir=workspace_root,
            include_git_log=include_git_log,
            commit_limit=commit_limit,
        ).to_dict()

    @mcp.tool()
    def agile_requirements(
        notes: str,
        project_context: str = "",
        constraints: str = "",
    ) -> dict[str, object]:
        """Extract functional and non-functional requirements from stakeholder notes."""
        return requirements_skill.run(
            notes,
            project_context=project_context,
            constraints=constraints,
        ).to_dict()

    @mcp.tool()
    def agile_user_stories(
        requirements: str,
        persona: str = "",
        definition_of_done: str = "",
    ) -> dict[str, object]:
        """Convert requirements into INVEST user stories with Given/When/Then criteria."""
        return user_stories_skill.run(
            requirements,
            persona=persona,
            definition_of_done=definition_of_done,
        ).to_dict()

    @mcp.tool()
    def agile_sprint_planning(
        backlog: str,
        team_capacity_points: int | None = None,
        sprint_days: int = 10,
        sprint_goal: str = "",
        team_notes: str = "",
    ) -> dict[str, object]:
        """Create a capacity-aware sprint plan from prioritized backlog items."""
        return sprint_planning_skill.run(
            backlog,
            team_capacity_points=team_capacity_points,
            sprint_days=sprint_days,
            sprint_goal=sprint_goal,
            team_notes=team_notes,
        ).to_dict()

    @mcp.tool()
    def agile_code_review(
        diff: str = "",
        file_paths: list[str] | None = None,
        base_ref: str | None = None,
        focus: str = "",
    ) -> dict[str, object]:
        """Review a git diff or workspace files using the local LLM."""
        return code_review_skill.run(
            diff,
            file_paths=file_paths,
            repo_dir=workspace_root,
            base_ref=base_ref,
            focus=focus,
        ).to_dict()

    return mcp


def main() -> None:
    config = MCPServerConfig.from_env()
    logging.basicConfig(level=getattr(logging, config.log_level, logging.INFO))
    server = create_mcp_server(config=config)
    server.run(transport=config.transport)


if __name__ == "__main__":
    main()

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from config.settings import (
    VALID_LOG_LEVELS,
    LogLevelType,
    MCPServerConfig,
    TransportType,
)
from llm.local_llm import OllamaHTTPClient, build_default_llm
from orchestrator.maestro import Maestro
from skills._common import LocalLLMClient

__all__ = [
    "LogLevelType",
    "MCPServerConfig",
    "Maestro",
    "OllamaHTTPClient",
    "TransportType",
    "VALID_LOG_LEVELS",
    "build_default_llm",
    "create_mcp_server",
    "main",
]


def create_mcp_server(
    config: MCPServerConfig | None = None,
    llm: LocalLLMClient | None = None,
) -> FastMCP:
    maestro = Maestro(config=config, llm=llm)
    cfg = maestro.config
    if cfg.transport != "stdio" and cfg.host.strip().lower() not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing non-loopback MCP_HOST '{cfg.host}' for '{cfg.transport}' without authentication."
        )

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
        return maestro.list_skills()

    @mcp.tool()
    def research_topic(
        query: str,
        max_sources: int = 5,
        max_chars_per_source: int = 1500,
        extra_context: str = "",
    ) -> dict[str, object]:
        """Research a question using local documents and the local LLM."""
        return maestro.research_topic(
            query,
            max_sources=max_sources,
            max_chars_per_source=max_chars_per_source,
            extra_context=extra_context,
        )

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
        return maestro.meeting_assistant(
            notes,
            mode=mode,
            transcript_path=transcript_path,
            title=title,
            attendees=attendees,
            meeting_date=meeting_date,
        )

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
        return maestro.project_update(
            updates,
            audience=audience,
            project_name=project_name,
            period=period,
            blockers=blockers,
            next_steps=next_steps,
            source_files=source_files,
            include_git_log=include_git_log,
            commit_limit=commit_limit,
        )

    @mcp.tool()
    def agile_requirements(
        notes: str,
        project_context: str = "",
        constraints: str = "",
    ) -> dict[str, object]:
        """Extract functional and non-functional requirements from stakeholder notes."""
        return maestro.agile_requirements(
            notes,
            project_context=project_context,
            constraints=constraints,
        )

    @mcp.tool()
    def agile_user_stories(
        requirements: str,
        persona: str = "",
        definition_of_done: str = "",
    ) -> dict[str, object]:
        """Convert requirements into INVEST user stories with Given/When/Then criteria."""
        return maestro.agile_user_stories(
            requirements,
            persona=persona,
            definition_of_done=definition_of_done,
        )

    @mcp.tool()
    def agile_sprint_planning(
        backlog: str,
        team_capacity_points: int | None = None,
        sprint_days: int = 10,
        sprint_goal: str = "",
        team_notes: str = "",
    ) -> dict[str, object]:
        """Create a capacity-aware sprint plan from prioritized backlog items."""
        return maestro.agile_sprint_planning(
            backlog,
            team_capacity_points=team_capacity_points,
            sprint_days=sprint_days,
            sprint_goal=sprint_goal,
            team_notes=team_notes,
        )

    @mcp.tool()
    def agile_code_review(
        diff: str = "",
        file_paths: list[str] | None = None,
        base_ref: str | None = None,
        focus: str = "",
    ) -> dict[str, object]:
        """Review a git diff or workspace files using the local LLM."""
        return maestro.agile_code_review(
            diff,
            file_paths=file_paths,
            base_ref=base_ref,
            focus=focus,
        )

    return mcp


def main() -> None:
    config = MCPServerConfig.from_env()
    logging.basicConfig(level=getattr(logging, config.log_level, logging.INFO))
    server = create_mcp_server(config=config)
    server.run(transport=config.transport)


if __name__ == "__main__":
    main()

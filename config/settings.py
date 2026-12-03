"""Application configuration and environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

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

        raw_port = os.getenv("MCP_PORT", "").strip() or "8000"
        port = int(raw_port)
        if not 1 <= port <= 65535:
            raise ValueError(f"MCP_PORT must be between 1 and 65535, got {port}.")

        raw_timeout = os.getenv("LLM_TIMEOUT_SECONDS", "").strip() or "120"
        timeout_seconds = float(raw_timeout)
        if timeout_seconds <= 0:
            raise ValueError(f"LLM_TIMEOUT_SECONDS must be > 0, got {timeout_seconds}.")

        return cls(
            host=os.getenv("MCP_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=port,
            transport=transport,
            log_level=_parse_log_level(os.getenv("LOG_LEVEL", "INFO")),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "llama3"),
            llm_timeout_seconds=timeout_seconds,
            workspace_dir=workspace,
            knowledge_dirs=knowledge_dirs,
        )

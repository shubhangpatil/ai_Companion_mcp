from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

from mcp_server import MCPServerConfig, create_mcp_server

T = TypeVar("T")


def _run_coro(coro: Coroutine[Any, Any, T]) -> T:
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        return exc.value


class FakeLLMClient:
    def __init__(self, response: str = "MCP mock response") -> None:
        self.response = response
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls.append((prompt, system_prompt))
        return self.response


class TestMCPServer(unittest.TestCase):
    def test_lists_all_companion_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = MCPServerConfig(
                workspace_dir=Path(tmpdir),
                knowledge_dirs=(Path(tmpdir),),
            )
            server = create_mcp_server(config=config, llm=FakeLLMClient())

            tools = _run_coro(server.list_tools())
            tool_names = {tool.name for tool in tools}

            self.assertEqual(
                tool_names,
                {
                    "list_skills",
                    "research_topic",
                    "meeting_assistant",
                    "project_update",
                    "agile_requirements",
                    "agile_user_stories",
                    "agile_sprint_planning",
                    "agile_code_review",
                },
            )

    def test_calls_research_meeting_and_project_update_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            (workspace / "guide.md").write_text(
                "Local companion uses FastMCP over stdio.",
                encoding="utf-8",
            )
            (workspace / "standup.txt").write_text(
                "Alice finished MCP server setup.",
                encoding="utf-8",
            )

            llm = FakeLLMClient("Done.")
            config = MCPServerConfig(
                workspace_dir=workspace,
                knowledge_dirs=(workspace,),
            )
            server = create_mcp_server(config=config, llm=llm)

            research_out = _run_coro(
                server.call_tool("research_topic", {"query": "How does FastMCP run?"})
            )
            meeting_out = _run_coro(
                server.call_tool(
                    "meeting_assistant",
                    {"transcript_path": "standup.txt", "mode": "summarize"},
                )
            )
            update_out = _run_coro(
                server.call_tool(
                    "project_update",
                    {"updates": "Completed MCP server", "audience": "team"},
                )
            )

            research_payload = self._extract_payload(research_out)
            meeting_payload = self._extract_payload(meeting_out)
            update_payload = self._extract_payload(update_out)

            self.assertTrue(research_payload["used_local_context"])
            self.assertEqual(research_payload["sources"][0]["path"], "guide.md")
            self.assertEqual(meeting_payload["mode"], "summarize")
            self.assertEqual(meeting_payload["metadata"]["transcript_file"], "standup.txt")
            self.assertEqual(update_payload["audience"], "team")

    def test_calls_agile_tools_and_list_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            (workspace / "app.py").write_text("def ping():\n    return 'ok'\n", encoding="utf-8")

            server = create_mcp_server(
                config=MCPServerConfig(workspace_dir=workspace, knowledge_dirs=(workspace,)),
                llm=FakeLLMClient("Agile OK"),
            )

            skills_out = self._extract_payload(_run_coro(server.call_tool("list_skills", {})))
            req_out = self._extract_payload(
                _run_coro(server.call_tool("agile_requirements", {"notes": "Need audit logs"}))
            )
            review_out = self._extract_payload(
                _run_coro(server.call_tool("agile_code_review", {"file_paths": ["app.py"]}))
            )

            self.assertEqual(len(skills_out["skills"]), 7)
            self.assertEqual(req_out["skill"], "agile_requirements")
            self.assertEqual(review_out["metadata"]["reviewed_files"], ["app.py"])

    @staticmethod
    def _extract_payload(result: object) -> dict[str, object]:
        if isinstance(result, tuple):
            _, structured = result
            if isinstance(structured, dict):
                return structured
        if isinstance(result, dict):
            return result
        if isinstance(result, list) and result:
            first = result[0]
            text = getattr(first, "text", None)
            if isinstance(text, str):
                return json.loads(text)
        raise AssertionError(f"Unexpected call_tool result format: {result!r}")


if __name__ == "__main__":
    unittest.main()

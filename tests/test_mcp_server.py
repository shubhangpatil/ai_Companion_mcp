from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import MagicMock, patch

import httpx

from llm.local_llm import generate_json_with_client
from mcp_server import MCPServerConfig, OllamaHTTPClient, create_mcp_server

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
            tool_names = {tool.name for tool in _run_coro(server.list_tools())}
            listed_names = {entry["name"] for entry in skills_out["skills"]}
            self.assertTrue(listed_names.issubset(tool_names))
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


class TestOllamaAndConfig(unittest.TestCase):
    def test_ollama_client_parses_message_and_rejects_bad_payloads(self) -> None:
        mock_http = MagicMock(spec=httpx.Client)
        client = OllamaHTTPClient(
            base_url="http://localhost:11434/",
            model="llama3",
            client=mock_http,
        )

        ok_resp = MagicMock()
        ok_resp.json.return_value = {"message": {"content": "hello"}}
        mock_http.post.return_value = ok_resp
        self.assertEqual(client.generate("hi", system_prompt="sys", model="mistral"), "hello")
        self.assertEqual(mock_http.post.call_args.args[0], "/api/chat")
        self.assertEqual(mock_http.post.call_args.kwargs["json"]["model"], "mistral")

        legacy_resp = MagicMock()
        legacy_resp.json.return_value = {"response": "fallback"}
        mock_http.post.return_value = legacy_resp
        self.assertEqual(client.generate("hi"), "fallback")

        bad_json_resp = MagicMock()
        bad_json_resp.json.side_effect = ValueError("not json")
        mock_http.post.return_value = bad_json_resp
        with self.assertRaises(RuntimeError):
            client.generate("hi")

        list_resp = MagicMock()
        list_resp.json.return_value = ["unexpected"]
        mock_http.post.return_value = list_resp
        with self.assertRaises(RuntimeError):
            client.generate("hi")

        mock_http.post.side_effect = httpx.ConnectError("down")
        with self.assertRaises(RuntimeError):
            client.generate("hi")

        # Injected client should not be closed by OllamaHTTPClient.close()
        client.close()
        mock_http.close.assert_not_called()

    def test_ollama_client_owns_and_closes_default_http_client(self) -> None:
        with patch("llm.local_llm.httpx.Client") as client_cls:
            owned = MagicMock()
            client_cls.return_value = owned
            with OllamaHTTPClient(base_url="http://localhost:11434/") as client:
                self.assertEqual(client.base_url, "http://localhost:11434")
            owned.close.assert_called_once()

    def test_ollama_generate_json_handles_fences_prose_and_repair(self) -> None:
        mock_http = MagicMock(spec=httpx.Client)
        client = OllamaHTTPClient(client=mock_http)

        fenced = MagicMock()
        fenced.json.return_value = {"message": {"content": "```json\n{\"skill\": \"research_topic\"}\n```"}}
        mock_http.post.return_value = fenced
        self.assertEqual(client.generate_json("plan"), {"skill": "research_topic"})
        self.assertEqual(mock_http.post.call_args.kwargs["json"]["format"], "json")

        prose = MagicMock()
        prose.json.return_value = {
            "message": {
                "content": "Example: {\"example\": 0}\n```json\n{\"steps\": [1, 2]}\n```"
            }
        }
        mock_http.post.return_value = prose
        self.assertEqual(client.generate_json("plan"), {"steps": [1, 2]})

        bad_first = MagicMock()
        bad_first.json.return_value = {"message": {"content": "not json"}}
        good_second = MagicMock()
        good_second.json.return_value = {"message": {"content": "{\"fixed\": true}"}}
        mock_http.post.side_effect = [bad_first, good_second]
        self.assertEqual(client.generate_json("plan", retries=1), {"fixed": True})

        always_bad = MagicMock()
        always_bad.json.return_value = {"message": {"content": "[1, 2, 3]"}}
        mock_http.post.side_effect = [always_bad, always_bad]
        with self.assertRaises(RuntimeError):
            client.generate_json("plan", retries=1)

    def test_generate_json_with_generic_client(self) -> None:
        llm = FakeLLMClient('{"intent": "research"}')
        self.assertEqual(generate_json_with_client(llm, "classify"), {"intent": "research"})

    def test_config_from_env_parses_paths_and_transport_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            docs = ws / "docs"
            docs.mkdir()
            with patch.dict(
                os.environ,
                {
                    "WORKSPACE_DIR": str(ws),
                    "KNOWLEDGE_DIRS": "",
                    "MCP_TRANSPORT": "invalid",
                },
                clear=False,
            ):
                cfg = MCPServerConfig.from_env()
            self.assertEqual(cfg.knowledge_dirs, (docs.resolve(),))
            self.assertEqual(cfg.transport, "stdio")

            with patch.dict(os.environ, {"MCP_PORT": "", "LLM_TIMEOUT_SECONDS": ""}, clear=False):
                blank_cfg = MCPServerConfig.from_env()
            self.assertEqual(blank_cfg.port, 8000)
            self.assertEqual(blank_cfg.llm_timeout_seconds, 120.0)

            with patch.dict(os.environ, {"MCP_PORT": "0"}, clear=False):
                with self.assertRaises(ValueError):
                    MCPServerConfig.from_env()
            with patch.dict(os.environ, {"LLM_TIMEOUT_SECONDS": "-5"}, clear=False):
                with self.assertRaises(ValueError):
                    MCPServerConfig.from_env()


if __name__ == "__main__":
    unittest.main()

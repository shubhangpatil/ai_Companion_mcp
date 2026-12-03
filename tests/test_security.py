"""Unit tests for permissions and input validation."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp_server import MCPServerConfig, create_mcp_server
from skills._common import read_safe_local_file
from skills.agile.code_review import CodeReviewSkill
from skills.agile.requirements import RequirementsSkill
from skills.meetings.skill import MeetingsSkill
from skills.project_updates.skill import ProjectUpdatesSkill
from skills.research.skill import ResearchSkill


class _StubLLM:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return "ok"


class TestSecurityGuards(unittest.TestCase):
    def test_research_finds_docs_under_dot_parent_and_skips_dot_or_venv_children(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            docs_dir = Path(tmpdir) / ".hidden_parent" / "docs"
            docs_dir.mkdir(parents=True)
            (docs_dir / "guide.md").write_text("FastMCP setup guide", encoding="utf-8")
            (docs_dir / "secrets.json").write_text('{"api_key": "FastMCP-secret"}', encoding="utf-8")
            (docs_dir / ".secret.md").write_text("FastMCP secret token", encoding="utf-8")
            venv_dir = docs_dir / ".venv"
            venv_dir.mkdir()
            (venv_dir / "lib.py").write_text("FastMCP lib", encoding="utf-8")

            skill = ResearchSkill(llm=_StubLLM(), knowledge_dirs=[docs_dir])
            result = skill.run("FastMCP")

            self.assertEqual([s.path for s in result.sources], ["guide.md"])

    def test_research_rejects_non_positive_max_chars_per_source(self) -> None:
        skill = ResearchSkill(llm=_StubLLM())
        with self.assertRaises(ValueError):
            skill.run("FastMCP", max_chars_per_source=0)
        with self.assertRaises(ValueError):
            skill.run("FastMCP", max_chars_per_source=-10)

    def test_read_safe_local_file_blocks_traversal_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            big = root / "big.txt"
            big.write_text("x" * 20, encoding="utf-8")

            with self.assertRaises(ValueError):
                read_safe_local_file("../outside.txt", allowed_dir=root)
            with self.assertRaises(ValueError):
                read_safe_local_file("big.txt", allowed_dir=root, max_file_bytes=10)

    def test_read_safe_local_file_blocks_env_git_and_keys_but_allows_gitignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text("SECRET=123", encoding="utf-8")
            (root / ".env.local").write_text("SECRET=456", encoding="utf-8")
            (root / "cert.pem").write_text("PRIVATE KEY", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("[remote]", encoding="utf-8")
            (root / ".gitignore").write_text(".env\n", encoding="utf-8")

            for blocked in (".env", ".env.local", "cert.pem", ".git/config"):
                with self.assertRaises(ValueError):
                    read_safe_local_file(blocked, allowed_dir=root)

            content, rel = read_safe_local_file(".gitignore", allowed_dir=root)
            self.assertEqual(rel, ".gitignore")
            self.assertIn(".env", content)

    def test_skills_reject_bare_str_sequences_and_non_string_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")

            meetings = MeetingsSkill(llm=_StubLLM(), allowed_dir=root)
            with self.assertRaises(ValueError):
                meetings.run("notes", attendees="Alice")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                meetings.run(123)  # type: ignore[arg-type]

            updates = ProjectUpdatesSkill(llm=_StubLLM(), allowed_dir=root)
            with self.assertRaises(ValueError):
                updates.run(source_files="a.py")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                updates.run("done", commit_limit=501)

            review = CodeReviewSkill(llm=_StubLLM())
            with self.assertRaises(ValueError):
                review.run(file_paths="a.py", repo_dir=root)  # type: ignore[arg-type]
            # Blank whitespace base_ref is treated as unset, so file_paths still works.
            res = review.run(file_paths=["a.py"], repo_dir=root, base_ref="   ")
            self.assertIsNone(res.metadata["base_ref"])

            req = RequirementsSkill(llm=_StubLLM())
            with self.assertRaises(ValueError):
                req.run(["not", "a", "str"])  # type: ignore[arg-type]

    def test_mcp_server_rejects_non_loopback_http_without_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = MCPServerConfig(
                host="0.0.0.0",
                transport="sse",
                workspace_dir=Path(tmpdir),
                knowledge_dirs=(Path(tmpdir),),
            )
            with self.assertRaises(ValueError):
                create_mcp_server(config=cfg, llm=_StubLLM())

    def test_code_review_blocks_flag_base_ref_and_surfaces_git_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
            skill = CodeReviewSkill(llm=_StubLLM())

            with self.assertRaises(ValueError):
                skill.run(repo_dir=repo, base_ref="--output=/tmp/pwn")
            with self.assertRaises(ValueError):
                skill.run(file_paths=["a.py"], repo_dir=repo, base_ref="main")

            failed = subprocess.CompletedProcess(
                args=["git"], returncode=128, stdout="", stderr="unknown revision 'badref'"
            )
            with patch("skills.agile.code_review.subprocess.run", return_value=failed):
                with self.assertRaises(ValueError) as ctx:
                    skill.run(repo_dir=repo, base_ref="badref")
            self.assertIn("unknown revision", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

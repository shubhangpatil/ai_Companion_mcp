from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skills.agile.code_review import CodeReviewSkill
from skills.agile.requirements import RequirementsSkill
from skills.agile.sprint_planning import SprintPlanningSkill
from skills.agile.user_stories import UserStoriesSkill
from skills.meetings.skill import MeetingsSkill
from skills.project_updates.skill import ProjectUpdatesSkill
from skills.research.skill import ResearchSkill


class FakeLLMClient:
    def __init__(self, response: str = "Mock LLM output") -> None:
        self.response = response
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls.append((prompt, system_prompt))
        return self.response


class TestResearchSkill(unittest.TestCase):
    def test_research_uses_local_docs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc = Path(tmpdir) / "auth.md"
            doc.write_text("MCP server uses local bearer token authentication.", encoding="utf-8")

            llm = FakeLLMClient("Uses bearer token auth.")
            skill = ResearchSkill(llm=llm, knowledge_dirs=[tmpdir])
            result = skill.run("How does authentication work?")

            self.assertTrue(result.used_local_context)
            self.assertEqual(len(result.sources), 1)
            self.assertEqual(result.sources[0].path, "auth.md")
            self.assertEqual(result.answer, "Uses bearer token auth.")
            self.assertIn("Executive Summary", llm.calls[0][0])


class TestMeetingsSkill(unittest.TestCase):
    def test_summarize_from_notes_and_metadata(self) -> None:
        llm = FakeLLMClient("Summary: Approved Phase A scope.")
        skill = MeetingsSkill(llm=llm)

        result = skill.run(
            "Discussed Group A skills. Alice will implement meetings by Friday.",
            mode="action_items",
            title="Weekly Sync",
            attendees=["Alice", "Bob"],
            meeting_date="2026-12-02",
        )

        self.assertEqual(result.mode, "action_items")
        self.assertEqual(result.output, "Summary: Approved Phase A scope.")
        self.assertEqual(result.metadata["attendees"], ["Alice", "Bob"])
        self.assertIn("Weekly Sync", llm.calls[0][0])

    def test_reads_transcript_safely_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transcript = Path(tmpdir) / "standup.txt"
            transcript.write_text("Bob: Finished research skill.", encoding="utf-8")

            llm = FakeLLMClient("Done.")
            skill = MeetingsSkill(llm=llm, allowed_dir=tmpdir)
            result = skill.run(transcript_path="standup.txt", mode="summarize")

            self.assertEqual(result.metadata["transcript_file"], "standup.txt")
            self.assertIn("Finished research skill.", llm.calls[0][0])

            with self.assertRaises(ValueError):
                skill.run(transcript_path="../secret.txt")

    def test_rejects_invalid_mode_or_empty_input(self) -> None:
        skill = MeetingsSkill(llm=FakeLLMClient())
        with self.assertRaises(ValueError):
            skill.run("notes", mode="unknown")
        with self.assertRaises(ValueError):
            skill.run("   ")


class TestProjectUpdatesSkill(unittest.TestCase):
    def test_generates_executive_update_from_notes_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            status_file = Path(tmpdir) / "sprint_notes.md"
            status_file.write_text("- Completed local research skill", encoding="utf-8")

            llm = FakeLLMClient("Status: On Track")
            skill = ProjectUpdatesSkill(llm=llm, allowed_dir=tmpdir)
            result = skill.run(
                "Wrapped up Group A prompts.",
                audience="executive",
                project_name="skills_mcp",
                period="Week 1",
                blockers="None",
                next_steps="Build MCP server bindings",
                source_files=["sprint_notes.md"],
            )

            self.assertEqual(result.audience, "executive")
            self.assertEqual(result.metadata["source_files"], ["sprint_notes.md"])
            self.assertIn("skills_mcp", llm.calls[0][0])
            self.assertIn("Completed local research skill", llm.calls[0][0])

    def test_rejects_invalid_audience_empty_input_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill = ProjectUpdatesSkill(llm=FakeLLMClient(), allowed_dir=tmpdir)
            with self.assertRaises(ValueError):
                skill.run("Progress", audience="invalid")
            with self.assertRaises(ValueError):
                skill.run()
            with self.assertRaises(ValueError):
                skill.run(source_files=["../outside.md"])

    def test_includes_git_log_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            llm = FakeLLMClient("Changelog")
            skill = ProjectUpdatesSkill(llm=llm, allowed_dir=tmpdir)
            proc = subprocess.CompletedProcess(
                args=["git"], returncode=0, stdout="abc1234 Add MCP tool\n", stderr=""
            )
            with patch("skills.project_updates.skill.subprocess.run", return_value=proc):
                result = skill.run(repo_dir=tmpdir, include_git_log=True, commit_limit=5)
            self.assertTrue(result.metadata["used_git_log"])
            self.assertIn("abc1234 Add MCP tool", llm.calls[0][0])


class TestAgileSkills(unittest.TestCase):
    def test_requirements_skill_loads_md_prompt(self) -> None:
        llm = FakeLLMClient("FR-1: Support SSO login.")
        skill = RequirementsSkill(llm=llm)

        result = skill.run("Users need SSO login.", project_context="Internal portal")
        self.assertEqual(result.skill, "agile_requirements")
        self.assertIn("Functional Requirements", llm.calls[0][1] or "")
        self.assertIn("Users need SSO login.", llm.calls[0][0])

    def test_requirements_skill_rejects_empty_notes(self) -> None:
        skill = RequirementsSkill(llm=FakeLLMClient())
        with self.assertRaises(ValueError):
            skill.run("   ")

    def test_user_stories_skill(self) -> None:
        llm = FakeLLMClient("As a developer, I want SSO login...")
        skill = UserStoriesSkill(llm=llm)

        result = skill.run("FR-1: Support SSO login.", persona="Developer")
        self.assertEqual(result.skill, "agile_user_stories")
        self.assertEqual(result.metadata["persona"], "Developer")
        self.assertIn("Given / When / Then", llm.calls[0][1] or "")

    def test_sprint_planning_skill_validation_and_run(self) -> None:
        llm = FakeLLMClient("Sprint Goal: Deliver SSO MVP")
        skill = SprintPlanningSkill(llm=llm)

        result = skill.run(
            "Story 1 (5 pts), Story 2 (3 pts)",
            team_capacity_points=13,
            sprint_days=10,
        )
        self.assertEqual(result.skill, "agile_sprint_planning")
        self.assertEqual(result.metadata["team_capacity_points"], 13)
        self.assertIn("13 story points", llm.calls[0][0])

        with self.assertRaises(ValueError):
            skill.run("Story 1", team_capacity_points=0)

    def test_code_review_skill_with_local_file_and_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            target = repo / "sample.py"
            target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

            llm = FakeLLMClient("Looks clean; add type hints.")
            skill = CodeReviewSkill(llm=llm)
            result = skill.run(file_paths=["sample.py"], repo_dir=repo, focus="Typing")

            self.assertEqual(result.skill, "agile_code_review")
            self.assertEqual(result.metadata["reviewed_files"], ["sample.py"])
            self.assertIn("def add(a, b):", llm.calls[0][0])

            with self.assertRaises(ValueError):
                skill.run(file_paths=["../outside.py"], repo_dir=repo)

            with self.assertRaises(ValueError):
                skill.run()


if __name__ == "__main__":
    unittest.main()

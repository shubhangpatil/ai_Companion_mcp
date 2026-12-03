from __future__ import annotations

from skills._common import optional_str
from skills.agile._base import AgileSkillResult, MarkdownAgileSkill


class SprintPlanningSkill(MarkdownAgileSkill):
    name = "agile_sprint_planning"
    description = "Create a capacity-aware sprint plan from prioritized backlog items."
    prompt_file = "sprint_planning.md"

    def run(
        self,
        backlog: str,
        *,
        team_capacity_points: int | None = None,
        sprint_days: int = 10,
        sprint_goal: str = "",
        team_notes: str = "",
    ) -> AgileSkillResult:
        cleaned_backlog = self._require_non_empty(backlog, "backlog")
        cleaned_goal = optional_str(sprint_goal, "sprint_goal")
        cleaned_team_notes = optional_str(team_notes, "team_notes")
        if team_capacity_points is not None and (
            not isinstance(team_capacity_points, int)
            or isinstance(team_capacity_points, bool)
            or team_capacity_points <= 0
        ):
            raise ValueError("team_capacity_points must be > 0.")
        if not isinstance(sprint_days, int) or isinstance(sprint_days, bool) or sprint_days <= 0:
            raise ValueError("sprint_days must be > 0.")

        capacity_lines = [f"Sprint Duration: {sprint_days} working days"]
        if team_capacity_points is not None:
            capacity_lines.append(f"Team Capacity: {team_capacity_points} story points")

        sections = [
            ("Backlog Items", cleaned_backlog),
            ("Sprint Parameters", "\n".join(capacity_lines)),
            ("Proposed Sprint Goal", cleaned_goal),
            ("Team Availability / Notes", cleaned_team_notes),
            (
                "Output Format",
                "1. Recommended Sprint Goal\n"
                "2. Selected Items & Subtasks\n"
                "3. Risks, Blockers & Dependencies\n"
                "4. Deferred Items",
            ),
        ]
        return self._generate_result(
            sections,
            metadata={
                "team_capacity_points": team_capacity_points,
                "sprint_days": sprint_days,
            },
        )

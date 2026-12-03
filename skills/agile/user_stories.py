from __future__ import annotations

from skills._common import optional_str
from skills.agile._base import AgileSkillResult, MarkdownAgileSkill


class UserStoriesSkill(MarkdownAgileSkill):
    name = "agile_user_stories"
    description = "Convert requirements into INVEST user stories with acceptance criteria."
    prompt_file = "user_stories.md"

    def run(
        self,
        requirements: str,
        *,
        persona: str = "",
        definition_of_done: str = "",
    ) -> AgileSkillResult:
        cleaned_requirements = self._require_non_empty(requirements, "requirements")
        cleaned_persona = optional_str(persona, "persona")
        cleaned_dod = optional_str(definition_of_done, "definition_of_done")
        sections = [
            ("Requirements / Feature Scope", cleaned_requirements),
            ("Target Persona", cleaned_persona),
            ("Team Definition of Done", cleaned_dod),
            (
                "Output Format",
                "For each story provide:\n"
                "- Title & Story ID\n"
                "- User Story (As a / I want / So that)\n"
                "- Acceptance Criteria (Given / When / Then)\n"
                "- Relative Size (XS/S/M/L) & Dependencies",
            ),
        ]
        return self._generate_result(
            sections,
            metadata={
                "persona": cleaned_persona or None,
                "has_definition_of_done": bool(cleaned_dod),
            },
        )

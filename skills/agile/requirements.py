from __future__ import annotations

from skills._common import optional_str
from skills.agile._base import AgileSkillResult, MarkdownAgileSkill


class RequirementsSkill(MarkdownAgileSkill):
    name = "agile_requirements"
    description = "Extract structured functional and non-functional requirements from notes."
    prompt_file = "requirements.md"

    def run(
        self,
        notes: str,
        *,
        project_context: str = "",
        constraints: str = "",
    ) -> AgileSkillResult:
        cleaned_notes = self._require_non_empty(notes, "notes")
        cleaned_context = optional_str(project_context, "project_context")
        cleaned_constraints = optional_str(constraints, "constraints")
        sections = [
            ("Stakeholder Notes", cleaned_notes),
            ("Project Context", cleaned_context),
            ("Constraints", cleaned_constraints),
            (
                "Output Format",
                "1. Functional Requirements (FR-*)\n"
                "2. Non-Functional Requirements (NFR-*)\n"
                "3. Assumptions\n"
                "4. Dependencies & Risks\n"
                "5. Open Questions",
            ),
        ]
        return self._generate_result(
            sections,
            metadata={
                "has_project_context": bool(cleaned_context),
                "has_constraints": bool(cleaned_constraints),
            },
        )

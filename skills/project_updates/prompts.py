PROJECT_UPDATES_SYSTEM_PROMPT = (
    "You are a reliable project communications assistant running locally. "
    "Synthesize accurate status updates strictly from the provided progress notes, "
    "source files, and commit history. Never invent completion percentages, dates, or metrics."
)

AUDIENCE_INSTRUCTIONS: dict[str, str] = {
    "executive": (
        "Write an executive-ready status update:\n"
        "1. Overall Status (On Track / At Risk / Blocked — based strictly on input)\n"
        "2. Key Highlights & Milestones Completed\n"
        "3. Risks, Blockers & Decisions Needed\n"
        "4. Upcoming Focus"
    ),
    "team": (
        "Write a practical internal team update:\n"
        "1. Completed Work\n"
        "2. In Progress\n"
        "3. Blockers & Dependencies\n"
        "4. Next Priorities"
    ),
    "stakeholder": (
        "Write a clear stakeholder update:\n"
        "1. Progress Summary\n"
        "2. Delivered Outcomes\n"
        "3. Schedule / Scope Risks\n"
        "4. Next Milestones"
    ),
    "changelog": (
        "Write concise release notes / changelog entries grouped into:\n"
        "- Added\n"
        "- Changed / Improved\n"
        "- Fixed\n"
        "- Known Issues / Notes (only if present in input)"
    ),
}

"""
Session 5 — Specialist configs + fixed handoff table.

No orchestrator loop here — only data the LangGraph team runner will use.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.agents.team.prompts import (
    DIAGRAM_MAKER_PROMPT,
    PLANNER_PROMPT,
    QUIZ_MASTER_PROMPT,
    RESEARCHER_PROMPT,
    SUMMARIZER_PROMPT,
    TUTOR_PROMPT,
)

# Why: stop endless specialist ping-pong; team runner enforces this later.
MAX_HANDOFFS = 2

# Canonical agent ids used in configs and the handoff table.
ORCHESTRATOR = "orchestrator"
RESEARCHER = "researcher"
TUTOR = "tutor"
QUIZ_MASTER = "quiz_master"
PLANNER = "planner"
SUMMARIZER = "summarizer"
DIAGRAM_MAKER = "diagram_maker"

SPECIALIST_NAMES = (
    RESEARCHER,
    TUTOR,
    QUIZ_MASTER,
    PLANNER,
    SUMMARIZER,
    DIAGRAM_MAKER,
)


@dataclass(frozen=True)
class SpecialistConfig:
    """One specialist: prompt, tool subset, who it may hand off to."""

    name: str
    system_instruction: str
    tool_names: tuple[str, ...]
    can_hand_off_to: tuple[str, ...]
    # Why: optional soft cap per agent; None means caller uses the team default.
    max_steps: int | None = 3


# Why: one table for instructors — who may call whom (never back to orchestrator).
HANDOFF_TABLE: dict[str, tuple[str, ...]] = {
    ORCHESTRATOR: (
        RESEARCHER,
        TUTOR,
        QUIZ_MASTER,
        PLANNER,
        SUMMARIZER,
        DIAGRAM_MAKER,
    ),
    RESEARCHER: (TUTOR, QUIZ_MASTER, SUMMARIZER, DIAGRAM_MAKER),
    TUTOR: (),
    QUIZ_MASTER: (),
    PLANNER: (),
    SUMMARIZER: (),
    DIAGRAM_MAKER: (),
}


SPECIALISTS: dict[str, SpecialistConfig] = {
    RESEARCHER: SpecialistConfig(
        name=RESEARCHER,
        system_instruction=RESEARCHER_PROMPT,
        tool_names=(
            "search_documents",
            "get_table",
            "describe_figure",
            "summarize_page",
        ),
        can_hand_off_to=HANDOFF_TABLE[RESEARCHER],
        max_steps=3,
    ),
    TUTOR: SpecialistConfig(
        name=TUTOR,
        system_instruction=TUTOR_PROMPT,
        tool_names=(
            "search_documents",
            "get_table",
            "describe_figure",
            "summarize_page",
        ),
        can_hand_off_to=HANDOFF_TABLE[TUTOR],
        max_steps=3,
    ),
    QUIZ_MASTER: SpecialistConfig(
        name=QUIZ_MASTER,
        system_instruction=QUIZ_MASTER_PROMPT,
        tool_names=("generate_quiz", "search_documents", "get_table"),
        can_hand_off_to=HANDOFF_TABLE[QUIZ_MASTER],
        max_steps=3,
    ),
    PLANNER: SpecialistConfig(
        name=PLANNER,
        system_instruction=PLANNER_PROMPT,
        tool_names=("list_sources", "search_documents", "summarize_page"),
        can_hand_off_to=HANDOFF_TABLE[PLANNER],
        max_steps=3,
    ),
    SUMMARIZER: SpecialistConfig(
        name=SUMMARIZER,
        system_instruction=SUMMARIZER_PROMPT,
        tool_names=("list_sources", "search_documents", "summarize_page"),
        can_hand_off_to=HANDOFF_TABLE[SUMMARIZER],
        max_steps=3,
    ),
    DIAGRAM_MAKER: SpecialistConfig(
        name=DIAGRAM_MAKER,
        system_instruction=DIAGRAM_MAKER_PROMPT,
        tool_names=(
            "search_documents",
            "describe_figure",
            "summarize_page",
            "get_table",
        ),
        can_hand_off_to=HANDOFF_TABLE[DIAGRAM_MAKER],
        max_steps=3,
    ),
}


def _normalize_specialist_name(name: str) -> str:
    """Map display names like 'Quiz Master' to quiz_master."""
    key = str(name or "").strip().lower().replace("-", " ").replace("_", " ")
    key = " ".join(key.split())
    aliases = {
        "researcher": RESEARCHER,
        "tutor": TUTOR,
        "quiz master": QUIZ_MASTER,
        "quizmaster": QUIZ_MASTER,
        "quiz_master": QUIZ_MASTER,
        "planner": PLANNER,
        "summarizer": SUMMARIZER,
        "summary": SUMMARIZER,
        "diagram maker": DIAGRAM_MAKER,
        "diagrammaker": DIAGRAM_MAKER,
        "diagram_maker": DIAGRAM_MAKER,
    }
    if key in aliases:
        return aliases[key]
    underscored = key.replace(" ", "_")
    return aliases.get(underscored, underscored)


def get_specialist(name: str) -> SpecialistConfig:
    """
    Return the config for a specialist name.

    Raises ValueError with a clear message when the name is unknown.
    """
    key = _normalize_specialist_name(name)
    cfg = SPECIALISTS.get(key)
    if cfg is None:
        allowed = ", ".join(SPECIALIST_NAMES)
        raise ValueError(
            f"Unknown specialist: {name!r}. Choose from: {allowed}."
        )
    return cfg

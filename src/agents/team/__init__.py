"""
Session 5 — Multi-agent team (LangChain + LangGraph).

Orchestrator routes; specialists answer. Built as a StateGraph translation of
the classroom plain-Python team loop.
"""

from src.agents.team.graph import MAX_TEAM_STEPS, build_team_graph, run_team
from src.agents.team.prompts import (
    DATA_NOT_INSTRUCTIONS,
    DIAGRAM_MAKER_PROMPT,
    ORCHESTRATOR_PROMPT,
    PLANNER_PROMPT,
    QUIZ_MASTER_PROMPT,
    RESEARCHER_PROMPT,
    SUMMARIZER_PROMPT,
    TUTOR_PROMPT,
)
from src.agents.team.specialists import (
    DIAGRAM_MAKER,
    HANDOFF_TABLE,
    MAX_HANDOFFS,
    ORCHESTRATOR,
    PLANNER,
    QUIZ_MASTER,
    RESEARCHER,
    SPECIALIST_NAMES,
    SPECIALISTS,
    SUMMARIZER,
    TUTOR,
    SpecialistConfig,
    get_specialist,
)

__all__ = [
    "DATA_NOT_INSTRUCTIONS",
    "DIAGRAM_MAKER",
    "DIAGRAM_MAKER_PROMPT",
    "HANDOFF_TABLE",
    "MAX_HANDOFFS",
    "MAX_TEAM_STEPS",
    "ORCHESTRATOR",
    "ORCHESTRATOR_PROMPT",
    "PLANNER",
    "PLANNER_PROMPT",
    "QUIZ_MASTER",
    "QUIZ_MASTER_PROMPT",
    "RESEARCHER",
    "RESEARCHER_PROMPT",
    "SPECIALIST_NAMES",
    "SPECIALISTS",
    "SUMMARIZER",
    "SUMMARIZER_PROMPT",
    "SpecialistConfig",
    "TUTOR",
    "TUTOR_PROMPT",
    "build_team_graph",
    "get_specialist",
    "run_team",
]

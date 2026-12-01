"""Session 5 — specialist configs, prompts, and LangGraph wiring (no API)."""

from __future__ import annotations

import pytest

from src.agents.team import (
    DATA_NOT_INSTRUCTIONS,
    DIAGRAM_MAKER,
    HANDOFF_TABLE,
    MAX_HANDOFFS,
    MAX_TEAM_STEPS,
    ORCHESTRATOR,
    PLANNER,
    QUIZ_MASTER,
    RESEARCHER,
    SPECIALIST_NAMES,
    SPECIALISTS,
    SUMMARIZER,
    TUTOR,
    build_team_graph,
    get_specialist,
    run_team,
)
from src.agents.tools import HANDOFF_TOOL_NAME, TOOL_IMPLS


def test_max_handoffs_is_two():
    assert MAX_HANDOFFS == 2
    assert MAX_TEAM_STEPS >= 1


def test_each_specialist_tools_exist_in_registry():
    for name, cfg in SPECIALISTS.items():
        assert cfg.name == name
        assert cfg.tool_names, f"{name} must list tools"
        for tool in cfg.tool_names:
            assert tool in TOOL_IMPLS, f"{name}: unknown tool {tool!r}"
    assert HANDOFF_TOOL_NAME in TOOL_IMPLS


def test_tool_sets_match_design():
    assert set(get_specialist(RESEARCHER).tool_names) == {
        "search_documents",
        "get_table",
        "describe_figure",
        "summarize_page",
    }
    assert set(get_specialist(TUTOR).tool_names) == {
        "search_documents",
        "get_table",
        "describe_figure",
        "summarize_page",
    }
    assert "generate_quiz" not in get_specialist(TUTOR).tool_names
    assert set(get_specialist(QUIZ_MASTER).tool_names) == {
        "generate_quiz",
        "search_documents",
        "get_table",
    }
    assert set(get_specialist(PLANNER).tool_names) == {
        "list_sources",
        "search_documents",
        "summarize_page",
    }
    assert set(get_specialist(SUMMARIZER).tool_names) == {
        "list_sources",
        "search_documents",
        "summarize_page",
    }
    assert set(get_specialist(DIAGRAM_MAKER).tool_names) == {
        "search_documents",
        "describe_figure",
        "summarize_page",
        "get_table",
    }


def test_handoff_table_only_references_real_agents():
    known = set(SPECIALIST_NAMES) | {ORCHESTRATOR}
    assert set(HANDOFF_TABLE.keys()) == known
    for src, targets in HANDOFF_TABLE.items():
        for dest in targets:
            assert dest in known, f"{src} → unknown {dest!r}"
            assert dest != ORCHESTRATOR


def test_handoff_rules_match_design():
    assert set(HANDOFF_TABLE[ORCHESTRATOR]) == set(SPECIALIST_NAMES)
    assert set(HANDOFF_TABLE[RESEARCHER]) == {
        TUTOR,
        QUIZ_MASTER,
        SUMMARIZER,
        DIAGRAM_MAKER,
    }
    assert HANDOFF_TABLE[TUTOR] == ()
    assert HANDOFF_TABLE[QUIZ_MASTER] == ()
    assert HANDOFF_TABLE[PLANNER] == ()
    assert HANDOFF_TABLE[SUMMARIZER] == ()
    assert HANDOFF_TABLE[DIAGRAM_MAKER] == ()
    assert PLANNER not in HANDOFF_TABLE[RESEARCHER]


def test_get_specialist_accepts_new_agent_display_names():
    assert get_specialist("Summarizer").name == SUMMARIZER
    assert get_specialist("Diagram Maker").name == DIAGRAM_MAKER


def test_specialist_can_hand_off_to_matches_table():
    for name, cfg in SPECIALISTS.items():
        assert cfg.can_hand_off_to == HANDOFF_TABLE[name]


def test_get_specialist_unknown_name_rejected():
    with pytest.raises(ValueError, match="Unknown specialist"):
        get_specialist("librarian")


def test_get_specialist_accepts_display_names():
    assert get_specialist("Quiz Master").name == QUIZ_MASTER
    assert get_specialist("researcher").name == RESEARCHER


def test_every_prompt_contains_data_not_instructions():
    assert DATA_NOT_INSTRUCTIONS
    for name, cfg in SPECIALISTS.items():
        assert DATA_NOT_INSTRUCTIONS in cfg.system_instruction, name


def test_quiz_master_keeps_answer_key_rules():
    text = get_specialist(QUIZ_MASTER).system_instruction
    assert "ONE question" in text or "one question" in text.lower()
    assert "[[ANSWER_KEY:" in text


def test_langgraph_team_compiles():
    graph = build_team_graph()
    assert graph is not None


def test_run_team_empty_question_abstains():
    result = run_team("   ")
    assert result["answer"] == "I couldn't find that in your documents."
    assert result["steps"] == 0
    assert result["had_evidence"] is False

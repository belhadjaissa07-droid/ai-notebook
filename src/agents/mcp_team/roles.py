"""
Role registry: the team's org chart as data.

A role declares
* which MCP tools it may see (least privilege: tools are filtered client-side
  before the model is bound, so a role cannot call what it cannot see);
* which roles it may transfer to (the handoff tool's `agent` argument is a
  Literal built from this list, so the MODEL'S SCHEMA enforces the table);
* a one-line description that becomes the supervisor's routing menu.

Add a role here (plus its prompt) and the graph, the supervisor's Route
schema and the tests pick it up. No graph code changes.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.agents.mcp_team import prompts

SUPERVISOR = "supervisor"

RESEARCHER = "researcher"
TUTOR = "tutor"
QUIZ_MASTER = "quiz_master"
PLANNER = "planner"
SUMMARIZER = "summarizer"
DIAGRAM_MAKER = "diagram_maker"


@dataclass(frozen=True)
class Role:
    name: str
    description: str
    prompt: str
    tools: tuple[str, ...]
    handoffs: tuple[str, ...] = ()

    @property
    def can_hand_off(self) -> bool:
        return bool(self.handoffs)


_PAGE_TOOLS = ("search_documents", "get_table", "describe_figure", "summarize_page")

ROLES: dict[str, Role] = {
    r.name: r
    for r in (
        Role(
            name=RESEARCHER,
            description="gathers cited evidence (search, tables, figures, pages); "
            "can pass it on to tutor, quiz_master, summarizer or diagram_maker",
            prompt=prompts.RESEARCHER_PROMPT,
            tools=_PAGE_TOOLS,
            handoffs=(TUTOR, QUIZ_MASTER, SUMMARIZER, DIAGRAM_MAKER),
        ),
        Role(
            name=TUTOR,
            description="explains a concept step by step from evidence",
            prompt=prompts.TUTOR_PROMPT,
            tools=_PAGE_TOOLS,
        ),
        Role(
            name=QUIZ_MASTER,
            description="asks one quiz question, or grades the student's answer",
            prompt=prompts.QUIZ_MASTER_PROMPT,
            tools=("generate_quiz", "search_documents", "get_table"),
        ),
        Role(
            name=PLANNER,
            description="builds a short study plan from what is indexed",
            prompt=prompts.PLANNER_PROMPT,
            tools=("list_sources", "search_documents", "summarize_page"),
        ),
        Role(
            name=SUMMARIZER,
            description="writes a concise, cited study summary",
            prompt=prompts.SUMMARIZER_PROMPT,
            tools=("list_sources", "search_documents", "summarize_page"),
        ),
        Role(
            name=DIAGRAM_MAKER,
            description="draws one Mermaid/ASCII diagram from evidence",
            prompt=prompts.DIAGRAM_MAKER_PROMPT,
            tools=("search_documents", "describe_figure", "summarize_page", "get_table"),
        ),
    )
}

ROLE_NAMES: tuple[str, ...] = tuple(ROLES)


def required_tools() -> set[str]:
    """Every MCP tool some role depends on: checked against the server at startup."""
    return {tool for role in ROLES.values() for tool in role.tools}


def supervisor_menu() -> str:
    return "\n".join(f"- {r.name}: {r.description}" for r in ROLES.values())


def _validate() -> None:
    for role in ROLES.values():
        unknown = set(role.handoffs) - set(ROLES)
        if unknown:
            raise ValueError(f"{role.name} hands off to unknown roles: {unknown}")
        if role.name in role.handoffs:
            raise ValueError(f"{role.name} cannot hand off to itself")


_validate()

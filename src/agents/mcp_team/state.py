"""
Graph state and per-run context.

STATE (checkpointed, per thread) vs CONTEXT (per run, never checkpointed):

* `TeamState` is what the graph reasons about. With a checkpointer it persists
  across turns of the same `thread_id`, which gives the team conversation
  memory (e.g. the quiz_master can grade an answer to its previous question).
* `TeamContext` holds live dependencies: the chat model, the MCP toolset bound
  to open sessions, the trace recorder. They are injected with LangGraph's
  `Runtime` so the graph is compiled once and stays free of globals.

Reducers: `messages` appends (add_messages); `route` appends; `evidence`
merges and dedupes. `prior_evidence` carries the last turn's citations
forward. Per-turn fields are reset at the start of each turn by the
`intake` node using `Overwrite`, which bypasses the reducer.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from src.agents.mcp_team.config import TeamSettings
    from src.agents.mcp_team.mcp_client import Toolset
    from src.agents.mcp_team.tracing import TraceRecorder

Status = Literal["running", "answered", "no_evidence", "recovered", "error"]


def merge_evidence(
    left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Append new citations, skipping ids we already hold."""
    out = list(left or [])
    seen = {c.get("id") for c in out}
    for cite in right or []:
        if cite.get("id") not in seen:
            seen.add(cite.get("id"))
            out.append(cite)
    return out


class TeamState(TypedDict, total=False):
    # Conversation memory (persisted across turns by the checkpointer).
    messages: Annotated[list[AnyMessage], add_messages]
    # Evidence from the previous turn: lets follow-ups ("grade my answer",
    # "explain that simpler") stay grounded without re-searching.
    prior_evidence: list[dict[str, Any]]
    # Per-turn working memory (reset by `intake`).
    question: str
    brief: str
    route: Annotated[list[str], operator.add]
    handoffs: int
    evidence: Annotated[list[dict[str, Any]], merge_evidence]
    answer: str
    answered_by: str
    status: Status


@dataclass(frozen=True)
class TeamContext:
    settings: "TeamSettings"
    model: "BaseChatModel"
    toolset: "Toolset"
    recorder: "TraceRecorder"

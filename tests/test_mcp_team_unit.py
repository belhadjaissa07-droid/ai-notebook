"""
MCP team: offline tests (no API key, no network, no subprocess).

* The REAL MCP server runs over an in-memory transport, so the protocol path
  (tools/list, tools/call, structured output, errors, interceptor) is exercised.
* The legacy document functions behind it are monkeypatched with fixtures.
* A scripted chat model plays the supervisor (structured output) and the
  specialists (tool calls, then text).
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import Field, ValidationError

from src.agents import tools as legacy
from src.agents.mcp_team import server
from src.agents.mcp_team.config import TeamSettings
from src.agents.mcp_team.graph import Route, build_graph, make_handoff_tool
from src.agents.mcp_team.mcp_client import load_toolset
from src.agents.mcp_team.prompts import DATA_NOT_INSTRUCTIONS, NO_EVIDENCE_ANSWER
from src.agents.mcp_team.roles import RESEARCHER, ROLE_NAMES, ROLES, TUTOR, required_tools
from src.agents.mcp_team.runner import arun_mcp_team

TABLE = {"id": "p3-table-1", "caption": "Table 1: Capacity.", "content": "| Morocco | 120 |"}
HIT = {"id": "p3-table-1", "type": "table", "page": 3, "score": 0.7, "text": "Table 1: Capacity. Morocco 120"}


# --------------------------------------------------------------------------- #
# Fixtures.                                                                   #
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def fake_documents(monkeypatch):
    monkeypatch.setattr(legacy, "search_documents", lambda query, limit=4: [HIT])
    monkeypatch.setattr(legacy, "get_table", lambda page: {"page": page, "tables": [TABLE]})


class ScriptedModel(BaseChatModel):
    """Supervisor routes come from `routes`; agent turns come from `turns`."""

    routes: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[AIMessage] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.turns.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: schema.model_validate(self.routes.pop(0)))


def call(name: str, call_id: str = "c1", **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@asynccontextmanager
async def in_memory_toolset(settings, recorder):
    async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
        yield await load_toolset({"study-docs": session}, recorder=recorder, settings=settings)


def run(question: str, model: ScriptedModel, *, thread_id: str | None = None, **settings: Any):
    return asyncio.run(
        arun_mcp_team(
            question,
            model=model,
            thread_id=thread_id or uuid.uuid4().hex,
            settings=TeamSettings(**settings),
            open_toolset=in_memory_toolset,
        )
    )


# --------------------------------------------------------------------------- #
# MCP server contract.                                                        #
# --------------------------------------------------------------------------- #
def test_server_advertises_every_tool_the_roles_need_read_only_and_typed():
    async def go():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as s:
            return (await s.list_tools()).tools

    tools = {t.name: t for t in asyncio.run(go())}
    assert required_tools() <= set(tools)
    for tool in tools.values():
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
        assert "items" in tool.outputSchema["properties"], tool.name


def test_server_returns_structured_evidence_and_reports_errors(monkeypatch):
    async def go():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as s:
            ok = await s.call_tool("get_table", {"page": 3})
            bad_arg = await s.call_tool("get_table", {"page": 0})
            monkeypatch.setattr(legacy, "get_table", lambda page: (_ for _ in ()).throw(FileNotFoundError("no index")))
            failure = await s.call_tool("get_table", {"page": 3})
            return ok, bad_arg, failure

    ok, bad_arg, failure = asyncio.run(go())
    assert ok.isError is False
    assert ok.structuredContent["found"] is True
    assert ok.structuredContent["items"][0] == {
        "id": "p3-table-1", "type": "table", "page": 3,
        "text": "Table 1: Capacity.\n| Morocco | 120 |", "score": None,
    }
    assert bad_arg.isError  # ge=1 enforced by the input schema
    assert failure.isError and "no index" in failure.content[0].text


def test_server_budget_truncates_but_stays_schema_valid(monkeypatch):
    monkeypatch.setattr(server, "MAX_RESULT_CHARS", 10)
    items = [server.EvidenceItem(id=str(i), type="text", text="x" * 8) for i in range(3)]
    result = server._result("t", items)
    assert result.truncated and result.found
    assert len(result.items) == 2 and result.items[1].text.endswith("[truncated]")


# --------------------------------------------------------------------------- #
# Typed routing + handoff contracts.                                          #
# --------------------------------------------------------------------------- #
def test_route_schema_rejects_unknown_roles():
    assert Route.model_validate({"next": TUTOR, "reason": "r"}).next == TUTOR
    with pytest.raises(ValidationError):
        Route.model_validate({"next": "orchestrator", "reason": "r"})


def test_handoff_tool_schema_only_allows_the_roles_table():
    for role in ROLES.values():
        if not role.can_hand_off:
            continue
        tool = make_handoff_tool(role)
        schema = tool.args_schema.model_json_schema()
        assert set(schema["properties"]["agent"]["enum"]) == set(role.handoffs)
        assert tool.return_direct is True


def test_every_role_prompt_treats_data_as_data():
    for role in ROLES.values():
        assert DATA_NOT_INSTRUCTIONS in role.prompt


def test_graph_has_one_node_per_role():
    nodes = set(build_graph().get_graph().nodes)
    assert set(ROLE_NAMES) <= nodes
    assert {"intake", "supervisor", "finalize", "respond"} <= nodes


def test_client_package_does_not_load_the_rag_stack():
    code = "import sys, src.agents.mcp_team; assert 'chromadb' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# --------------------------------------------------------------------------- #
# End-to-end orchestration (scripted model, real MCP protocol).               #
# --------------------------------------------------------------------------- #
def test_grounded_answer_through_mcp():
    model = ScriptedModel(
        routes=[{"next": TUTOR, "reason": "explain", "brief": "Table 1"}],
        turns=[call("search_documents", query="Table 1"), AIMessage(content="Morocco leads [page 3, p3-table-1].")],
    )
    r = run("Explain Table 1", model)
    assert r["status"] == "answered"
    assert r["answer"].startswith("Morocco leads")
    assert r["route"] == ["supervisor", TUTOR]
    assert r["citations"][0]["label"] == "[page 3, p3-table-1]"
    tool_rows = [row for row in r["trace"] if row["decision"] == "tool"]
    # The ContextVar carried the caller's identity into the MCP interceptor.
    assert len(tool_rows) == 1 and tool_rows[0]["agent"] == TUTOR
    assert tool_rows[0]["server"] == "study-docs" and tool_rows[0]["ok"] is True


def test_answer_without_tool_evidence_is_replaced_by_abstention():
    model = ScriptedModel(
        routes=[{"next": TUTOR, "reason": "r"}],
        turns=[AIMessage(content="Paris is the capital of France.")],
    )
    r = run("Capital of France?", model)
    assert r["answer"] == NO_EVIDENCE_ANSWER
    assert r["status"] == "no_evidence" and not r["had_evidence"]


def test_researcher_hands_off_and_evidence_flows_to_the_next_specialist():
    model = ScriptedModel(
        routes=[{"next": RESEARCHER, "reason": "find then explain"}],
        turns=[
            call("search_documents", query="capacity"),
            call("handoff", "h1", agent=TUTOR, brief="p3-table-1 has capacity"),
            AIMessage(content="Here is the explanation [page 3, p3-table-1]."),  # tutor, no tools
        ],
    )
    r = run("Find capacity data then explain it", model)
    assert r["route"] == ["supervisor", RESEARCHER, TUTOR]
    assert r["status"] == "answered"  # tutor grounded on the researcher's evidence
    assert any(row["decision"] == "handoff" for row in r["trace"])


def test_handoff_over_budget_is_blocked_and_finalized_from_evidence():
    model = ScriptedModel(
        routes=[{"next": RESEARCHER, "reason": "r"}],
        turns=[
            call("search_documents", query="capacity"),
            call("handoff", "h1", agent=TUTOR, brief="x"),
            AIMessage(content="Recovered answer [page 3, p3-table-1]."),  # finalize
        ],
    )
    r = run("Find and explain", model, max_handoffs=0)
    assert r["route"] == ["supervisor", RESEARCHER]
    assert r["status"] == "recovered"
    assert any(row["decision"] == "handoff_blocked" for row in r["trace"])


def test_model_call_budget_stops_specialist_and_finalize_recovers():
    model = ScriptedModel(
        routes=[{"next": TUTOR, "reason": "r"}],
        turns=[
            call("search_documents", query="capacity"),  # 1st (and last allowed) call
            AIMessage(content="Finalized [page 3, p3-table-1]."),  # finalize
        ],
    )
    r = run("Explain capacity", model, max_model_calls=1)
    assert r["status"] == "recovered"
    assert r["had_evidence"]  # evidence survived via the interceptor ledger
    assert any(row["decision"] == "budget_exhausted" for row in r["trace"])


def test_thread_memory_grounds_a_follow_up_on_the_previous_turn():
    thread = uuid.uuid4().hex
    first = ScriptedModel(
        routes=[{"next": "quiz_master", "reason": "quiz"}],
        turns=[call("get_table", page=3), AIMessage(content="Who leads? [[ANSWER_KEY: Morocco]]")],
    )
    run("Quiz me on table 1", first, thread_id=thread)

    second = ScriptedModel(
        routes=[{"next": "quiz_master", "reason": "grading"}],
        turns=[AIMessage(content="Correct, Morocco [page 3, p3-table-1].")],  # no tool call
    )
    r = run("Morocco", second, thread_id=thread)
    assert r["status"] == "answered"
    assert r["citations"] and r["citations"][0]["id"] == "p3-table-1"

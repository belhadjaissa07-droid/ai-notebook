"""
Run the MCP team: per-turn lifecycle, streaming, memory, sync bridge.

Lifecycle of one user turn:
    1. open MCP session(s), discover tools, check the contract;
    2. invoke the compiled graph with a `TeamContext` (model, toolset, recorder);
    3. close the sessions (the stdio server process exits with them).

The graph is compiled ONCE with a checkpointer. Pass the same `thread_id` on
every turn of a conversation to give the team memory; omit it for one-shot
questions.

`run_mcp_team` returns the same keys as Session 5's `run_team` (answer,
citations, trace, steps, stopped, had_evidence) so the Streamlit UI can swap
runners, plus `route`, `status`, `thread_id`, `tool_calls`.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.mcp_team.config import TeamSettings, make_chat_model
from src.agents.mcp_team.graph import build_graph
from src.agents.mcp_team.mcp_client import Toolset, connect
from src.agents.mcp_team.roles import SUPERVISOR
from src.agents.mcp_team.state import TeamContext
from src.agents.mcp_team.tracing import TraceRecorder

ToolsetFactory = Callable[[TeamSettings, TraceRecorder], AbstractAsyncContextManager[Toolset]]

# Why InMemorySaver: zero setup for class. In production swap for
# SqliteSaver / PostgresSaver: same interface, survives restarts.
_CHECKPOINTER = InMemorySaver()
_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph(checkpointer=_CHECKPOINTER)
    return _GRAPH


async def astream_mcp_team(
    question: str,
    *,
    thread_id: str | None = None,
    settings: TeamSettings | None = None,
    model: BaseChatModel | None = None,
    open_toolset: ToolsetFactory = connect,
) -> AsyncIterator[dict[str, Any]]:
    """
    Yield `{"node": name, "trace": [new rows]}` as each node finishes, then a
    final `{"result": {...}}`. Good for CLIs and live UIs.
    """
    settings = settings or TeamSettings()
    model = model or make_chat_model(settings)
    thread_id = thread_id or uuid.uuid4().hex
    recorder = TraceRecorder()
    graph = get_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.recursion_limit,
    }

    async with open_toolset(settings, recorder) as toolset:
        context = TeamContext(settings=settings, model=model, toolset=toolset, recorder=recorder)
        seen = 0
        async for chunk in graph.astream(
            {"messages": [HumanMessage(str(question or "").strip())]},
            config=config,
            context=context,
            stream_mode="updates",
        ):
            for node in chunk:
                yield {"node": node, "trace": recorder.rows[seen:]}
                seen = len(recorder.rows)

    values = (await graph.aget_state(config)).values
    status = values.get("status", "error")
    evidence = list(values.get("evidence") or [])
    if not evidence and status in ("answered", "recovered"):
        evidence = list(values.get("prior_evidence") or [])  # grounded on last turn
    yield {
        "result": {
            "answer": values.get("answer", ""),
            "citations": evidence,
            "trace": recorder.rows,
            "steps": recorder.model_calls,
            "stopped": status == "error",
            "had_evidence": bool(evidence),
            "route": [SUPERVISOR, *values.get("route", [])],
            "status": status,
            "thread_id": thread_id,
            "tool_calls": recorder.tool_calls,
        }
    }


async def arun_mcp_team(question: str, **kwargs: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    async for event in astream_mcp_team(question, **kwargs):
        result = event.get("result", result)
    return result


def run_mcp_team(question: str, **kwargs: Any) -> dict[str, Any]:
    """Sync entry point (Streamlit, scripts). Safe even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(arun_mcp_team(question, **kwargs))
    # Jupyter / async frameworks: run on a private loop in a worker thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, arun_mcp_team(question, **kwargs)).result()


def reset_memory(thread_id: str) -> None:
    """Forget one conversation."""
    _CHECKPOINTER.delete_thread(thread_id)

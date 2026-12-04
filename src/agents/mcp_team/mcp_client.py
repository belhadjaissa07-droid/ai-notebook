"""
MCP client side: connect, discover, filter, audit.

Three things an expert does that a quick demo skips:

1. **One session per run, not per call.** `MultiServerMCPClient.get_tools()`
   without a session opens a NEW connection for every tool call (for stdio
   that means spawning a new server process each time). We open one session
   per server for the whole user turn and bind the tools to it.

2. **Contract check at startup.** Roles name the tools they need; if the
   server does not advertise them we fail fast with a clear error instead of
   letting a model discover the gap mid-conversation.

3. **Interceptors for cross-cutting concerns.** Timing, timeouts and audit
   rows are added at the MCP layer, once, for every tool on every server.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession
from mcp.types import CallToolResult, TextContent

from src.agents.mcp_team.config import TeamSettings
from src.agents.mcp_team.roles import required_tools
from src.agents.mcp_team.tracing import (
    CURRENT_AGENT,
    TraceRecorder,
    citations_from_structured,
)


class ToolContractError(RuntimeError):
    """The MCP servers do not provide the tools the roles were designed for."""


class AuditInterceptor:
    """Times every MCP call, enforces a timeout, writes a trace row, logs evidence."""

    def __init__(self, recorder: TraceRecorder, timeout_s: float) -> None:
        self.recorder = recorder
        self.timeout_s = timeout_s

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[Any]],
    ) -> Any:
        started = perf_counter()
        try:
            result = await asyncio.wait_for(handler(request), timeout=self.timeout_s)
        except TimeoutError:
            # Why: return a tool error the model can read and recover from,
            # instead of crashing the whole team run.
            result = CallToolResult(
                isError=True,
                content=[
                    TextContent(
                        type="text",
                        text=f"Tool {request.name!r} timed out after {self.timeout_s}s.",
                    )
                ],
            )
        self.recorder.add(
            "tool",
            tool=request.name,
            args=request.args,
            result=_result_preview(result),
            ms=(perf_counter() - started) * 1000,
            server=request.server_name,
            ok=not _is_error(result),
        )
        if isinstance(result, CallToolResult) and not result.isError:
            self.recorder.evidence.extend(
                citations_from_structured(
                    result.structuredContent, tool=request.name, agent=CURRENT_AGENT.get()
                )
            )
        return result


def _is_error(result: Any) -> bool:
    if isinstance(result, CallToolResult):
        return bool(result.isError)
    if isinstance(result, ToolMessage):
        return result.status == "error"
    return False


def _result_preview(result: Any) -> Any:
    if isinstance(result, CallToolResult):
        if result.structuredContent is not None:
            sc = result.structuredContent
            return {"found": sc.get("found"), "items": len(sc.get("items") or [])}
        return " ".join(getattr(c, "text", "") for c in result.content)
    return getattr(result, "content", result)


@dataclass(frozen=True)
class Toolset:
    """All tools discovered across the connected MCP servers, by name."""

    tools: dict[str, BaseTool]

    def select(self, names: Iterable[str]) -> list[BaseTool]:
        missing = [n for n in names if n not in self.tools]
        if missing:
            raise ToolContractError(f"MCP tools not available: {missing}")
        return [self.tools[n] for n in names]

    def check_contract(self, required: Iterable[str]) -> None:
        missing = sorted(set(required) - set(self.tools))
        if missing:
            raise ToolContractError(
                f"Connected MCP servers are missing tools required by the team: "
                f"{missing}. Advertised: {sorted(self.tools)}"
            )


async def load_toolset(
    sessions: dict[str, ClientSession],
    *,
    recorder: TraceRecorder,
    settings: TeamSettings,
) -> Toolset:
    """Discover tools on already-open sessions (also used by tests with in-memory sessions)."""
    interceptor = AuditInterceptor(recorder, settings.tool_timeout_s)
    tools: dict[str, BaseTool] = {}
    for server_name, session in sessions.items():
        for tool in await load_mcp_tools(
            session, tool_interceptors=[interceptor], server_name=server_name
        ):
            if tool.name in tools:
                raise ToolContractError(
                    f"Tool name collision: {tool.name!r} is offered by more than one "
                    "server. Enable tool_name_prefix or rename one."
                )
            tools[tool.name] = tool
    toolset = Toolset(tools)
    toolset.check_contract(required_tools())
    return toolset


@asynccontextmanager
async def connect(
    settings: TeamSettings, recorder: TraceRecorder
) -> AsyncIterator[Toolset]:
    """Open one session per configured MCP server for the duration of a run."""
    client = MultiServerMCPClient(settings.connections)
    async with AsyncExitStack() as stack:
        sessions = {
            name: await stack.enter_async_context(client.session(name))
            for name in settings.connections
        }
        yield await load_toolset(sessions, recorder=recorder, settings=settings)

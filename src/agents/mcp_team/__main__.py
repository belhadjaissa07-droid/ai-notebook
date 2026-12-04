"""
CLI for the MCP team.

    python -m src.agents.mcp_team "Explain table 1"          # one question, live trace
    python -m src.agents.mcp_team --chat                      # multi-turn, shared memory
    python -m src.agents.mcp_team --tools                     # MCP discovery: what the server offers
    python -m src.agents.mcp_team --mermaid                   # print the graph as Mermaid
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid

from src.agents.mcp_team.config import TeamSettings
from src.agents.mcp_team.mcp_client import connect
from src.agents.mcp_team.runner import astream_mcp_team, get_graph
from src.agents.mcp_team.tracing import TraceRecorder


def _print_row(row: dict) -> None:
    decision, agent = row["decision"], row["agent"]
    if decision == "tool":
        mark = "✓" if row.get("ok", True) else "✗"
        print(f"   {mark} {agent:<13} mcp:{row['tool']}({json.dumps(row['args'])}) "
              f"→ {row['result_summary']}  [{row['ms']:.0f} ms]")
    elif decision in {"route", "route_fallback", "handoff"}:
        print(f" → {agent:<13} {decision}: {row['args']['agent']}  ({row['result_summary']})")
    else:
        print(f" • {agent:<13} {decision}: {row['result_summary'][:100]}")


async def _ask(question: str, thread_id: str, settings: TeamSettings) -> None:
    async for event in astream_mcp_team(question, thread_id=thread_id, settings=settings):
        for row in event.get("trace", []):
            _print_row(row)
        if "result" in event:
            r = event["result"]
            print("\n" + r["answer"] + "\n")
            print(f"route: {' → '.join(r['route'])} | status: {r['status']} | "
                  f"model calls: {r['steps']} | mcp calls: {r['tool_calls']} | "
                  f"citations: {len(r['citations'])}")


async def _list_tools(settings: TeamSettings) -> None:
    async with connect(settings, TraceRecorder()) as toolset:
        for name, tool in sorted(toolset.tools.items()):
            hints = {k: v for k, v in (tool.metadata or {}).items() if v}
            args = list((tool.args_schema or {}).get("properties", {}))
            print(f"- {name}({', '.join(args)})  {hints}\n    {tool.description}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.agents.mcp_team")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--thread", help="thread id (reuse for conversation memory)")
    parser.add_argument("--chat", action="store_true", help="interactive multi-turn session")
    parser.add_argument("--tools", action="store_true", help="list tools discovered over MCP")
    parser.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid")
    parser.add_argument("--model", help="override GEMINI_MODEL")
    args = parser.parse_args()

    settings = TeamSettings().with_overrides(model=args.model)
    if args.mermaid:
        print(get_graph().get_graph().draw_mermaid())
    elif args.tools:
        asyncio.run(_list_tools(settings))
    elif args.chat:
        thread_id = args.thread or uuid.uuid4().hex
        print(f"thread {thread_id}: empty line to quit")
        while question := input("\nyou> ").strip():
            asyncio.run(_ask(question, thread_id, settings))
    elif args.question:
        asyncio.run(_ask(args.question, args.thread or uuid.uuid4().hex, settings))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

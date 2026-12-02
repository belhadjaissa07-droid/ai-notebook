"""
Session 5 — LangChain tool-calling loop used inside LangGraph nodes.

Same job as Session 4's manual Gemini loop, but via ChatGoogleGenerativeAI +
LangChain StructuredTools (fresh messages each call; no shared history).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Annotated, Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import Field

from src.agents.tools import (
    HANDOFF_TOOL_NAME,
    MAX_TOOL_PAYLOAD_CHARS,
    TOOL_IMPLS,
    truncate_payload,
)
from src.llm.chat import DEFAULT_MODEL, get_api_key

NO_EVIDENCE_ANSWER = "I couldn't find that in your documents."


def _has_evidence(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_has_evidence(item) for item in value)
    if not isinstance(value, Mapping) or "error" in value:
        return False
    if value.get("ok") is False:
        return False
    if value.get("handoff"):
        return False
    for key in ("evidence", "tables", "figures", "sources", "text", "content"):
        if key in value and _has_evidence(value.get(key)):
            return True
    if any(
        k in value
        for k in ("id", "page", "type", "score", "multimodal_pages")
    ):
        return True
    return False


def _message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts).strip()
    return str(content or "").strip()


def _citation_from_result(tool_name: str, result: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(result, list):
        for item in result:
            if isinstance(item, Mapping):
                rows.append(
                    {
                        "document": item.get("id") or tool_name,
                        "page": item.get("page"),
                        "item_id": item.get("id"),
                        "label": f"[{item.get('id', tool_name)}]",
                        "snippet": str(item.get("text") or "")[:400],
                    }
                )
        return rows
    if not isinstance(result, Mapping):
        return rows
    if "evidence" in result and isinstance(result["evidence"], list):
        for item in result["evidence"]:
            if isinstance(item, Mapping):
                rows.append(
                    {
                        "document": item.get("id") or tool_name,
                        "page": item.get("page") or result.get("page"),
                        "item_id": item.get("id"),
                        "label": f"[{item.get('id', tool_name)}]",
                        "snippet": str(item.get("text") or "")[:400],
                    }
                )
    elif result.get("page") is not None:
        rows.append(
            {
                "document": tool_name,
                "page": result.get("page"),
                "item_id": "",
                "label": f"[page {result.get('page')}]",
                "snippet": json.dumps(result, ensure_ascii=False, default=str)[:400],
            }
        )
    return rows


def make_llm(*, model: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model or DEFAULT_MODEL,
        google_api_key=get_api_key(),
        temperature=temperature,
    )


def run_langchain_agent(
    user_message: str,
    *,
    system_instruction: str,
    tool_names: Sequence[str],
    max_steps: int,
    agent_label: str,
    temperature: float = 0.0,
    model: str | None = None,
    terminal_tools: Sequence[str] | None = None,
    handoff_impl: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Run a bounded LangChain tool-calling loop.

    Returns answer, trace rows, citations, steps, stopped, had_evidence, handoff.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    tools: list[BaseTool] = []
    tool_map: dict[str, BaseTool] = {}
    for name in tool_names:
        if name not in TOOL_IMPLS:
            raise ValueError(f"Unknown tool: {name}")
        tool = TOOL_IMPLS[name]
        if name == HANDOFF_TOOL_NAME and handoff_impl is not None:
            impl = handoff_impl

            def _handoff(
                agent: Annotated[
                    str,
                    Field(description="Specialist to hand off to."),
                ],
                reason: Annotated[str, Field(description="Short reason.")] = "",
                brief: Annotated[
                    str,
                    Field(description="DATA-only brief for the next specialist."),
                ] = "",
            ) -> dict[str, Any]:
                return impl(agent=agent, reason=reason, brief=brief)

            tool = StructuredTool.from_function(
                func=_handoff,
                name=HANDOFF_TOOL_NAME,
                description=TOOL_IMPLS[HANDOFF_TOOL_NAME].description,
            )
        tools.append(tool)
        tool_map[name] = tool

    terminal = set(terminal_tools or ())
    llm = make_llm(model=model, temperature=temperature)
    bound = llm.bind_tools(tools) if tools else llm

    messages: list[Any] = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_message),
    ]
    trace: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    had_evidence = False
    handoff_payload: dict[str, Any] | None = None
    steps = 0
    answer = ""
    stopped = False

    for turn in range(1, max_steps + 1):
        started = perf_counter()
        try:
            response = bound.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            trace.append(
                {
                    "step": turn,
                    "decision": "provider_error",
                    "tool": None,
                    "args": None,
                    "result_summary": f"{type(exc).__name__}: {exc}",
                    "ms": round((perf_counter() - started) * 1000, 2),
                    "agent": agent_label,
                }
            )
            return {
                "answer": f"{type(exc).__name__}: {exc}",
                "trace": trace,
                "citations": citations,
                "steps": steps + 1,
                "stopped": True,
                "had_evidence": had_evidence,
                "handoff": None,
            }

        steps += 1
        duration_ms = round((perf_counter() - started) * 1000, 2)
        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(response))

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            text = _message_text(response)
            decision = "final_answer" if text else "invalid_response"
            trace.append(
                {
                    "step": turn,
                    "decision": decision,
                    "tool": None,
                    "args": None,
                    "result_summary": (text[:240] if text else "empty"),
                    "ms": duration_ms,
                    "agent": agent_label,
                }
            )
            answer = text
            break

        messages.append(response)
        stop_after_tools = False
        for call in tool_calls:
            name = call.get("name") or "unknown_tool"
            args = call.get("args") or {}
            call_id = call.get("id") or name
            tool_started = perf_counter()
            try:
                if name not in tool_map:
                    raise ValueError(f"Unknown tool: {name}")
                raw = tool_map[name].invoke(args)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                raw = {"error": f"{type(exc).__name__}: {exc}"}
                status = "error"
            payload = truncate_payload(raw, MAX_TOOL_PAYLOAD_CHARS)
            if status == "ok" and name != HANDOFF_TOOL_NAME and _has_evidence(raw):
                had_evidence = True
                citations.extend(_citation_from_result(name, raw))
            if (
                status == "ok"
                and name == HANDOFF_TOOL_NAME
                and isinstance(raw, Mapping)
                and raw.get("ok")
                and raw.get("agent")
            ):
                handoff_payload = dict(raw)
                stop_after_tools = True

            summary = json.dumps(payload, ensure_ascii=False, default=str)
            if len(summary) > 240:
                summary = summary[:240] + "…"
            trace.append(
                {
                    "step": turn,
                    "decision": "handoff" if name == HANDOFF_TOOL_NAME else "tool",
                    "tool": name,
                    "args": args,
                    "result_summary": summary,
                    "ms": round((perf_counter() - tool_started) * 1000, 2),
                    "agent": agent_label,
                }
            )
            messages.append(
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False, default=str),
                    tool_call_id=call_id,
                    name=name,
                )
            )
            if name in terminal and status == "ok" and (
                name != HANDOFF_TOOL_NAME
                or (isinstance(raw, Mapping) and raw.get("ok"))
            ):
                stop_after_tools = True

        if stop_after_tools:
            break
    else:
        stopped = True
        answer = f"I couldn't finish within {max_steps} steps."
        trace.append(
            {
                "step": steps,
                "decision": "soft_cap",
                "tool": None,
                "args": None,
                "result_summary": answer,
                "ms": 0,
                "agent": agent_label,
            }
        )

    if handoff_payload:
        return {
            "answer": "",
            "trace": trace,
            "citations": citations,
            "steps": steps,
            "stopped": False,
            "had_evidence": had_evidence,
            "handoff": handoff_payload,
        }

    if not answer and not stopped:
        answer = NO_EVIDENCE_ANSWER if not had_evidence else ""
        stopped = not bool(answer)

    return {
        "answer": answer,
        "trace": trace,
        "citations": citations,
        "steps": steps,
        "stopped": stopped,
        "had_evidence": had_evidence,
        "handoff": None,
    }



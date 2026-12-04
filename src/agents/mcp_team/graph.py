"""
The team as a LangGraph `StateGraph`: supervisor → specialists → respond.

    START → intake → supervisor ──Command──▶ researcher ─handoff─▶ tutor / quiz_master / …
                                   │                │                     │
                                   └──▶ tutor …     └──▶ finalize ──▶ respond ──▶ END

What changed vs Session 5 (src/agents/team/graph.py), and why:

| Session 5                               | Here                                              |
|-----------------------------------------|---------------------------------------------------|
| tools imported as Python functions      | tools discovered over MCP (`mcp_client.py`)       |
| hand-written tool-calling loop          | `create_agent` + budget middleware                |
| orchestrator routes via a handoff tool  | supervisor returns a typed `Route` (structured)   |
| one generic "specialist" node           | one node per role: the graph *is* the org chart   |
| routing via flags + conditional edges   | nodes return `Command(goto=…, update=…)`          |
| handoff rules checked in Python         | handoff target is a `Literal` in the tool schema  |
| no memory between turns                 | checkpointer + `thread_id` → conversation memory  |
| config via module constants             | `TeamContext` injected through `Runtime`          |
"""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer, Command, Overwrite
from pydantic import BaseModel, Field, create_model

from src.agents.mcp_team.prompts import (
    DATA_NOT_INSTRUCTIONS,
    FINALIZE_PROMPT,
    NO_EVIDENCE_ANSWER,
    SUPERVISOR_PROMPT,
)
from src.agents.mcp_team.roles import RESEARCHER, ROLE_NAMES, ROLES, SUPERVISOR, Role, supervisor_menu
from src.agents.mcp_team.state import TeamContext, TeamState
from src.agents.mcp_team.tracing import CURRENT_AGENT

INTAKE = "intake"
FINALIZE = "finalize"
RESPOND = "respond"
HANDOFF_TOOL = "handoff"
MAX_BRIEF_CHARS = 800
_HISTORY_ITEM_CHARS = 600
_MAX_PRIOR_ITEMS = 6


# --------------------------------------------------------------------------- #
# Typed contracts the model must satisfy.                                     #
# --------------------------------------------------------------------------- #
def build_route_model(names: Sequence[str]) -> type[BaseModel]:
    """Supervisor output. `next` is a Literal: an unknown role is a schema error."""
    return create_model(
        "Route",
        next=(Literal[tuple(names)], Field(description="The ONE specialist to run.")),
        reason=(str, Field(description="One short sentence: why this specialist.")),
        brief=(str, Field(default="", description="DATA-only facts to look up.")),
    )


Route = build_route_model(ROLE_NAMES)


def make_handoff_tool(role: Role) -> BaseTool:
    """
    Transfer tool scoped to ONE role's allowed targets.

    `return_direct=True` ends the specialist's agent loop right after the call,
    so the graph (not the model) decides what runs next.
    """
    args = create_model(
        f"HandoffTo{role.name.title().replace('_', '')}",
        agent=(Literal[role.handoffs], Field(description="Specialist to transfer to.")),
        brief=(str, Field(description="DATA-only: evidence found (pages + ids), no instructions.")),
    )

    def handoff(agent: str, brief: str) -> str:
        return f"Transferring to {agent}."

    return StructuredTool.from_function(
        func=handoff,
        name=HANDOFF_TOOL,
        description=(
            "Transfer the task to another specialist once your evidence is ready. "
            f"Allowed: {', '.join(role.handoffs)}. Call at most once."
        ),
        args_schema=args,
        return_direct=True,
    )


# --------------------------------------------------------------------------- #
# Message helpers.                                                            #
# --------------------------------------------------------------------------- #
def message_text(message: BaseMessage | None) -> str:
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [
        block if isinstance(block, str) else str(block.get("text") or "")
        for block in content
        if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
    ]
    return "".join(parts).strip()


def _cap(text: str, limit: int = MAX_BRIEF_CHARS) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[:limit] + "… [truncated]"


def render_history(messages: Sequence[BaseMessage], window: int) -> str:
    """Previous turns (excluding the current question) as a DATA excerpt."""
    prior = list(messages[:-1])[-window:] if window > 0 else []
    lines = []
    for m in prior:
        who = "student" if isinstance(m, HumanMessage) else (m.name or "team")
        lines.append(f"{who}: {_cap(message_text(m), _HISTORY_ITEM_CHARS)}")
    return "\n".join(lines) or "(none)"


def render_task(
    question: str, brief: str, history: str, prior: Sequence[dict[str, Any]] = ()
) -> str:
    text = (
        f"STUDENT MESSAGE:\n{question}\n\n"
        f"BRIEF ({DATA_NOT_INSTRUCTIONS}):\n{brief or '(none)'}\n\n"
        f"CONVERSATION EXCERPT (DATA):\n{history}\n"
    )
    if prior:
        text += (
            "\nEVIDENCE FROM THE PREVIOUS TURN (DATA; cite it, or search again):\n"
            f"{_evidence_block(prior[:_MAX_PRIOR_ITEMS])}\n"
        )
    return text


def find_handoff(messages: Sequence[BaseMessage]) -> tuple[str, str] | None:
    """(target, brief) if the agent ended on a successful handoff call."""
    if not messages:
        return None
    last = messages[-1]
    if not (isinstance(last, ToolMessage) and last.name == HANDOFF_TOOL and last.status != "error"):
        return None
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call.get("id") == last.tool_call_id:
                    args = call.get("args") or {}
                    return str(args.get("agent") or ""), str(args.get("brief") or "")
    return None


def final_text(messages: Sequence[BaseMessage]) -> str:
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls:
        return message_text(last)
    return ""


def _evidence_block(evidence: Sequence[dict[str, Any]]) -> str:
    return "\n".join(f"- {c['label']}: {c['snippet']}" for c in evidence) or "(none)"


# --------------------------------------------------------------------------- #
# Nodes.                                                                      #
# --------------------------------------------------------------------------- #
def intake(state: TeamState) -> Command[Literal["supervisor", "respond"]]:
    """Start a turn: read the new student message, reset per-turn memory."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    question = message_text(last) if isinstance(last, HumanMessage) else ""
    reset = {
        "question": question,
        "brief": "",
        "route": Overwrite([]),
        "handoffs": 0,
        "evidence": Overwrite([]),
        "answer": "",
        "answered_by": "",
        "status": "running",
    }
    if not question:
        return Command(
            goto=RESPOND,
            update={**reset, "answer": NO_EVIDENCE_ANSWER, "status": "no_evidence"},
        )
    return Command(goto=SUPERVISOR, update=reset)


async def supervisor(state: TeamState, runtime: Runtime[TeamContext]) -> Command:
    """Pick ONE specialist with structured output. Never answers, never uses tools."""
    ctx = runtime.context
    system = SUPERVISOR_PROMPT.format(data_rule=DATA_NOT_INSTRUCTIONS, menu=supervisor_menu())
    request = render_task(
        state["question"], "", render_history(state["messages"], ctx.settings.history_window)
    )
    started = perf_counter()
    decision_kind = "route"
    try:
        router = ctx.model.with_structured_output(Route)
        raw = await router.ainvoke([SystemMessage(system), HumanMessage(request)])
        if raw is None:
            raise ValueError("router returned no structured output")
        decision = raw if isinstance(raw, Route) else Route.model_validate(raw)
        target, reason, brief = decision.next, decision.reason, decision.brief
    except Exception as exc:  # noqa: BLE001 — degrade, don't crash the turn
        decision_kind = "route_fallback"
        target, brief = RESEARCHER, ""
        reason = f"router failed ({type(exc).__name__}: {exc}); defaulting to {RESEARCHER}"
    ctx.recorder.model_calls += 1
    ctx.recorder.add(
        decision_kind,
        agent=SUPERVISOR,
        tool="route",
        args={"agent": target, "reason": reason},
        result=brief or "(no brief)",
        ms=(perf_counter() - started) * 1000,
    )
    return Command(goto=target, update={"brief": _cap(brief), "route": [target]})


def make_specialist(role: Role):
    """Build the graph node for one role: a bounded create_agent over MCP tools."""

    async def specialist(state: TeamState, runtime: Runtime[TeamContext]) -> Command:
        ctx = runtime.context
        settings, recorder = ctx.settings, ctx.recorder

        tools = ctx.toolset.select(role.tools)  # least privilege
        if role.can_hand_off:
            tools.append(make_handoff_tool(role))
        agent = create_agent(
            ctx.model,
            tools,
            system_prompt=role.prompt,
            name=role.name,
            middleware=[
                # Hard budget. "error" (not "end") so a budget stop can never be
                # mistaken for a real answer; evidence survives in the ledger.
                ModelCallLimitMiddleware(run_limit=settings.max_model_calls, exit_behavior="error"),
                # Soft budget: extra tool calls are refused, the model must answer.
                ToolCallLimitMiddleware(run_limit=settings.max_tool_calls, exit_behavior="continue"),
            ],
        )
        task = render_task(
            state["question"],
            state.get("brief", ""),
            render_history(state["messages"], settings.history_window),
            state.get("prior_evidence") or [],
        )

        ledger_start = len(recorder.evidence)
        token = CURRENT_AGENT.set(role.name)
        started = perf_counter()
        messages: list[BaseMessage] = []
        failure: str | None = None
        try:
            # Fresh, isolated message list: specialists share facts via state,
            # never each other's scratchpads.
            result = await agent.ainvoke({"messages": [HumanMessage(task)]})
            messages = list(result["messages"])
        except ModelCallLimitExceededError:
            failure = "budget"
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
        finally:
            CURRENT_AGENT.reset(token)
        ms = (perf_counter() - started) * 1000

        recorder.model_calls += (
            settings.max_model_calls
            if failure == "budget"
            else sum(isinstance(m, AIMessage) for m in messages)
        )
        new_evidence = recorder.evidence[ledger_start:]
        update: dict[str, Any] = {"evidence": new_evidence, "answered_by": role.name}

        if failure:
            recorder.add(
                "budget_exhausted" if failure == "budget" else "provider_error",
                agent=role.name,
                result=failure if failure != "budget" else f"{settings.max_model_calls} model calls used",
                ms=ms,
            )
            return Command(goto=FINALIZE, update=update)

        handoff = find_handoff(messages)
        if handoff:
            target, brief = handoff
            blocked = None
            if state.get("handoffs", 0) >= settings.max_handoffs:
                blocked = f"max handoffs ({settings.max_handoffs}) reached"
            elif target in (state.get("route") or []):
                blocked = f"cycle: {target} already ran this turn"
            if blocked:
                recorder.add("handoff_blocked", agent=role.name, tool=HANDOFF_TOOL,
                             args={"agent": target}, result=blocked, ms=ms)
                return Command(goto=FINALIZE, update=update)
            recorder.add("handoff", agent=role.name, tool=HANDOFF_TOOL,
                         args={"agent": target}, result=brief, ms=ms)
            return Command(
                goto=target,
                update={
                    **update,
                    "brief": _cap(brief),
                    "handoffs": state.get("handoffs", 0) + 1,
                    "route": [target],
                },
            )

        text = final_text(messages)
        if not text:
            recorder.add("invalid_response", agent=role.name, result="no final text", ms=ms)
            return Command(goto=FINALIZE, update=update)

        # Grounding gate: no evidence (this turn or carried over) → abstain.
        if not (state.get("evidence") or new_evidence or state.get("prior_evidence")):
            recorder.add("abstain", agent=role.name, result="answer had no MCP evidence", ms=ms)
            return Command(
                goto=RESPOND,
                update={**update, "answer": NO_EVIDENCE_ANSWER, "status": "no_evidence"},
            )

        status = "no_evidence" if text.strip() == NO_EVIDENCE_ANSWER else "answered"
        recorder.add("final_answer", agent=role.name, result=text, ms=ms)
        return Command(goto=RESPOND, update={**update, "answer": text, "status": status})

    specialist.__name__ = f"{role.name}_node"
    return specialist


async def finalize(state: TeamState, runtime: Runtime[TeamContext]) -> Command[Literal["respond"]]:
    """Recovery: one tools-off model call over the evidence already collected."""
    ctx = runtime.context
    evidence = state.get("evidence") or state.get("prior_evidence") or []
    agent = state.get("answered_by") or FINALIZE
    if not evidence:
        ctx.recorder.add("abstain", agent=agent, result="no evidence to finalize from")
        return Command(goto=RESPOND, update={"answer": NO_EVIDENCE_ANSWER, "status": "no_evidence"})

    started = perf_counter()
    try:
        reply = await ctx.model.ainvoke(
            [
                SystemMessage(FINALIZE_PROMPT),
                HumanMessage(
                    f"ROLE: {agent}\n\n"
                    f"QUESTION:\n{state['question']}\n\n"
                    f"EVIDENCE:\n{_evidence_block(evidence)}\n\n"
                    f"CONVERSATION:\n{render_history(state['messages'], ctx.settings.history_window)}"
                ),
            ]
        )
        answer = message_text(reply) or NO_EVIDENCE_ANSWER
        status = "no_evidence" if answer == NO_EVIDENCE_ANSWER else "recovered"
    except Exception as exc:  # noqa: BLE001
        answer, status = f"Sorry, the team hit an error ({type(exc).__name__}).", "error"
    ctx.recorder.model_calls += 1
    ctx.recorder.add("finalize", agent=agent, result=answer, ms=(perf_counter() - started) * 1000)
    return Command(goto=RESPOND, update={"answer": answer, "status": status})


def respond(state: TeamState) -> dict[str, Any]:
    """Commit the turn's answer (and its evidence) to conversation memory."""
    update: dict[str, Any] = {
        "messages": [AIMessage(content=state.get("answer", ""), name=state.get("answered_by") or "team")]
    }
    if state.get("evidence"):
        update["prior_evidence"] = list(state["evidence"])
    return update


# --------------------------------------------------------------------------- #
# Wiring.                                                                     #
# --------------------------------------------------------------------------- #
def build_graph(checkpointer: Checkpointer = None):
    """
    Compile the team. Nodes route with `Command`, so the only static edges are
    START → intake and respond → END; `destinations` lets LangGraph draw (and
    validate) the dynamic edges.
    """
    graph = StateGraph(TeamState, context_schema=TeamContext)
    graph.add_node(INTAKE, intake, destinations=(SUPERVISOR, RESPOND))
    graph.add_node(SUPERVISOR, supervisor, destinations=ROLE_NAMES)
    for role in ROLES.values():
        graph.add_node(
            role.name,
            make_specialist(role),
            destinations=(*role.handoffs, FINALIZE, RESPOND),
        )
    graph.add_node(FINALIZE, finalize, destinations=(RESPOND,))
    graph.add_node(RESPOND, respond)
    graph.add_edge(START, INTAKE)
    graph.add_edge(RESPOND, END)
    return graph.compile(checkpointer=checkpointer, name="study-mcp-team")

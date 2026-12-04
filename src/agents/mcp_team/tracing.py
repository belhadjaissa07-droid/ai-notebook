"""
Per-run trace recorder.

One recorder per user turn collects rows from the graph nodes AND from the MCP
interceptor (which runs deep inside the create_agent tool loop). The active
specialist is propagated with a ContextVar: asyncio copies the context into
the tool tasks, so the interceptor knows who called without any plumbing.

Rows keep the Session 4/5 shape (step, decision, tool, args, result_summary,
ms, agent) so the existing Streamlit trace panel can render them.

The recorder is also the EVIDENCE LEDGER: the interceptor sees every MCP
result, so grounding does not depend on parsing agent messages, and evidence
survives even when a specialist is stopped by its model-call budget.
"""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

CURRENT_AGENT: ContextVar[str] = ContextVar("mcp_team_current_agent", default="?")

_SUMMARY_CHARS = 240


def summarize(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= _SUMMARY_CHARS else text[:_SUMMARY_CHARS] + "…"


def citations_from_structured(content: Any, *, tool: str, agent: str) -> list[dict[str, Any]]:
    """EvidenceResult (server.py) → citation rows. Anything else → no evidence."""
    if not isinstance(content, dict) or not content.get("found"):
        return []
    rows = []
    for item in content.get("items") or []:
        if not isinstance(item, dict) or not str(item.get("text") or "").strip():
            continue
        page = item.get("page")
        item_id = str(item.get("id") or "")
        rows.append(
            {
                "id": item_id,
                "item_id": item_id,
                "page": page,
                "type": item.get("type"),
                "tool": tool,
                "agent": agent,
                "label": f"[page {page}, {item_id}]" if page is not None else f"[{item_id}]",
                "snippet": str(item["text"])[:400],
            }
        )
    return rows


@dataclass
class TraceRecorder:
    rows: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    model_calls: int = 0

    def add(
        self,
        decision: str,
        *,
        agent: str | None = None,
        tool: str | None = None,
        args: Any = None,
        result: Any = "",
        ms: float = 0.0,
        **extra: Any,
    ) -> None:
        self.rows.append(
            {
                "step": len(self.rows) + 1,
                "decision": decision,
                "tool": tool,
                "args": args,
                "result_summary": summarize(result),
                "ms": round(ms, 2),
                "agent": agent or CURRENT_AGENT.get(),
                **extra,
            }
        )

    @property
    def tool_calls(self) -> int:
        return sum(1 for r in self.rows if r["decision"] == "tool")

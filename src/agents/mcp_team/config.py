"""
Runtime settings for the MCP team: one frozen object, overridable per run.

Everything that is a policy (budgets, model, which MCP server to reach) lives
here instead of being sprinkled through the graph as module constants.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from src.llm.chat import DEFAULT_MODEL, get_api_key

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STUDY_SERVER = "study-docs"


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _default_connections() -> dict[str, dict[str, Any]]:
    """
    Where the tools live. Default: spawn the local server over stdio.

    Set MCP_STUDY_SERVER_URL (e.g. http://127.0.0.1:8765/mcp) to talk to a
    long-running server over Streamable HTTP instead: same tools, no code change.
    """
    url = os.getenv("MCP_STUDY_SERVER_URL", "").strip()
    if url:
        return {STUDY_SERVER: {"transport": "streamable_http", "url": url}}
    return {
        STUDY_SERVER: {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "src.agents.mcp_team.server"],
            "cwd": str(PROJECT_ROOT),
            # Why: stdio servers do NOT inherit the parent env by default.
            "env": {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
        }
    }


@dataclass(frozen=True)
class TeamSettings:
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    # Per specialist run: hard caps enforced by create_agent middleware.
    max_model_calls: int = _env_int("MCP_TEAM_MAX_MODEL_CALLS", 4)
    max_tool_calls: int = _env_int("MCP_TEAM_MAX_TOOL_CALLS", 6)
    # Team level: specialist → specialist transfers per user turn.
    max_handoffs: int = _env_int("MCP_TEAM_MAX_HANDOFFS", 2)
    # LangGraph super-step ceiling: a backstop, never the primary guard.
    recursion_limit: int = _env_int("MCP_TEAM_RECURSION_LIMIT", 25)
    tool_timeout_s: float = float(os.getenv("MCP_TOOL_TIMEOUT_S", "30"))
    # How many prior chat messages the supervisor/specialists may see (as DATA).
    history_window: int = _env_int("MCP_TEAM_HISTORY_WINDOW", 4)
    connections: dict[str, dict[str, Any]] = field(default_factory=_default_connections)

    def with_overrides(self, **changes: Any) -> "TeamSettings":
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


def make_chat_model(settings: TeamSettings):
    """Chat model factory. Imported lazily so tests can run without the SDK key."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.model,
        google_api_key=get_api_key(),
        temperature=settings.temperature,
    )

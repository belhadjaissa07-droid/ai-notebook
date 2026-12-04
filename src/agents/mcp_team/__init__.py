"""
Advanced multi-agent team: MCP for tools, LangGraph for orchestration.

The Session 5 team (src/agents/team) rebuilt the way a production system would
be: tools behind an MCP server, a supervisor with typed routing, one bounded
`create_agent` per role, `Command`-based handoffs, and checkpointed memory.

Importing this package does NOT load the RAG stack; only the MCP server
process (`python -m src.agents.mcp_team.server`) does.
"""

from src.agents.mcp_team.config import TeamSettings
from src.agents.mcp_team.graph import build_graph
from src.agents.mcp_team.roles import ROLE_NAMES, ROLES, Role
from src.agents.mcp_team.runner import (
    arun_mcp_team,
    astream_mcp_team,
    reset_memory,
    run_mcp_team,
)

__all__ = [
    "ROLES",
    "ROLE_NAMES",
    "Role",
    "TeamSettings",
    "arun_mcp_team",
    "astream_mcp_team",
    "build_graph",
    "reset_memory",
    "run_mcp_team",
]

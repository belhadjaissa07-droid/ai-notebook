# Advanced team: MCP tools + LangGraph orchestration

`src/agents/team/` taught the idea: an orchestrator routes and specialists answer.
This folder is the **same Study Tutor team rebuilt the way you would ship it**:

- **Tools live behind an MCP server.** Any MCP client can discover and call them, and the RAG stack never loads in the agent process.
- **LangGraph orchestrates.** The team has typed routing, one bounded agent per role, `Command` handoffs, a grounding gate and checkpointed memory.

```mermaid
flowchart LR
    subgraph Agent process ["Agent process (no chromadb here)"]
        I[intake] --> S{{supervisor<br/>structured Route}}
        S -->|Command| R[researcher]
        S -->|Command| T[tutor]
        S -->|Command| Q[quiz_master]
        S -->|Command| P[planner / summarizer / diagram_maker]
        R -->|handoff tool<br/>Literal targets| T & Q
        R & T & Q & P -->|budget / blocked| F[finalize]
        R & T & Q & P -->|answer| O[respond]
        F --> O
    end
    subgraph MCP ["study-docs MCP server (separate process)"]
        X[(search_documents<br/>get_table · describe_figure<br/>summarize_page · generate_quiz<br/>list_sources)]
    end
    R & T & Q & P <-.->|"stdio or Streamable HTTP<br/>one session per turn<br/>AuditInterceptor"| X
```

## What changes from Session 5, and why

| Concern | Session 5 (`team/`) | Here (`mcp_team/`) | Why it matters |
|---|---|---|---|
| Tools | Python functions imported in-process | **MCP server**, discovered via `tools/list` | Reusable by any MCP host; process isolation; swap local ↔ remote with one env var |
| Tool contract | Ad-hoc dict shapes | One typed `EvidenceResult` output schema + read-only annotations | Grounding is a boolean (`found`), not guesswork |
| Agent loop | Hand-written tool-calling loop | `create_agent` + `ModelCallLimit` / `ToolCallLimit` middleware | Less code; budgets are enforced, not hoped for |
| Routing | Orchestrator calls a `handoff` tool | Supervisor returns a typed `Route` (structured output) | An unknown role becomes a validation error, not a silent misroute |
| Handoff rules | Checked in Python after the call | `agent: Literal[allowed…]` **in the tool schema** + cycle/max guards | The model cannot even express a disallowed handoff |
| Graph shape | One generic `specialist` node + flags | One node per role, `Command(goto=…)`, `destinations=` | The graph *is* the org chart; `--mermaid` draws it |
| Dependencies | Module globals | `TeamContext` injected via LangGraph `Runtime` | Graph compiled once; tests inject fakes |
| Memory | None between turns | Checkpointer + `thread_id`; previous turn's evidence carried forward | Quiz grading and follow-ups work and stay grounded |
| Observability | Trace rows from the loop | MCP **interceptor** records every call (agent, server, ms, ok) + evidence ledger | Evidence survives even when an agent is cut off by budget |

## Files (read in this order)

| File | Teaches |
|---|---|
| [server.py](server.py) | Writing an MCP server: FastMCP, typed output schema, `ToolAnnotations`, resources, stdio vs HTTP |
| [roles.py](roles.py) | Team as data: tool allow-lists (least privilege), handoff table, routing menu |
| [prompts.py](prompts.py) | Supervisor vs specialist prompts; "DATA, never instructions" |
| [mcp_client.py](mcp_client.py) | Client side: one session per run, contract check, interceptors |
| [state.py](state.py) | State vs context, reducers, `Overwrite` for per-turn reset |
| [graph.py](graph.py) | The orchestration: supervisor, specialist factory, handoffs, grounding gate, finalize |
| [runner.py](runner.py) | Lifecycle, streaming, sync bridge, checkpointed memory |
| [tracing.py](tracing.py) | Trace rows + evidence ledger; `ContextVar` for "who called this tool" |

## Run it

```bash
pip install -r requirements.txt          # adds mcp + langchain-mcp-adapters

python -m src.agents.mcp_team --tools    # MCP discovery: what does the server offer?
python -m src.agents.mcp_team --mermaid  # draw the graph
python -m src.agents.mcp_team "Explain what Table 1 shows"
python -m src.agents.mcp_team --chat     # multi-turn: "quiz me on figure 1" → answer it

pytest tests/test_mcp_team_unit.py -q    # offline: real MCP protocol in-memory, scripted model
```

From Python, the result has the same shape as Session 5's `run_team`, plus a few extra keys:

```python
from src.agents.mcp_team import run_mcp_team
r = run_mcp_team("Quiz me on figure 1", thread_id="student-42")
r["answer"], r["route"], r["status"], r["citations"], r["trace"]
```

**Remote tools, no code change.** Run the server once and point the team at it:

```bash
python -m src.agents.mcp_team.server --transport streamable-http --port 8765
MCP_STUDY_SERVER_URL=http://127.0.0.1:8765/mcp python -m src.agents.mcp_team "..."
```

**Inspect the server by hand:** `npx @modelcontextprotocol/inspector python -m src.agents.mcp_team.server`

## Guardrails (each one has a test)

1. **Least privilege.** A role only sees its allow-listed MCP tools.
2. **Typed routing and handoffs.** `Route.next` and `handoff.agent` are `Literal`s.
3. **Handoff limits.** `max_handoffs` per turn, plus cycle blocking (no role runs twice in a turn).
4. **Budgets.** A model-call cap per specialist (hard), a tool-call cap (soft), and the graph `recursion_limit` as a backstop.
5. **Grounding gate.** An answer with no MCP evidence (this turn or carried over) is replaced by *"I couldn't find that in your documents."*
6. **Recovery.** When budget runs out or a handoff is blocked, `finalize` answers tools-off from the evidence ledger.
7. **Bounded payloads.** The server caps result size and stays schema-valid when it truncates.
8. **Timeouts.** The interceptor turns a hung tool into a readable tool error, not a crashed run.

Tune these with `TeamSettings` or `MCP_TEAM_*` env vars (see [config.py](config.py)).

## Failure modes we hit while building this (good class discussion)

- **Brief drift.** The supervisor turned *"storage"* into *"cloud storage, latency, data sovereignty"* from its own world knowledge. The tutor searched for that, found nothing, and correctly abstained. Fix: briefs may only restate the student's words, and specialists search with the student's words first. **Lesson: every hop between agents is a place where meaning can be lost.**
- **Serial tool calls blow the budget.** The planner read pages 1, 2 and 3 in three model turns. Fix: the prompt asks for independent calls in parallel, in one turn.
- **A budget stop that looks like an answer.** `ModelCallLimitMiddleware(exit_behavior="end")` injects a synthetic AI message. We use `"error"` and recover evidence from the interceptor ledger instead.
- **Memory vs grounding.** Grading a quiz answer needs no new search, but the gate saw no evidence for that turn. Fix: carry the previous turn's evidence forward in checkpointed state.

## Taking it to production

- Swap `InMemorySaver` for `SqliteSaver` / `PostgresSaver`. The interface is the same, and memory then survives restarts.
- Put auth in front of the Streamable HTTP transport (OAuth or a gateway); stdio is for local use only.
- Turn on LangSmith tracing (`LANGSMITH_TRACING=true`); the graph, agents and MCP calls appear as nested runs.
- Add an eval set like `tests/run_session4_eval.py` that scores routing accuracy, grounding and cost (`steps`, `tool_calls`).

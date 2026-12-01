"""Streamlit pieces shown under an answer: source chips, preview pane, developer trace."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from src.rag import format_context
from src.ui.helpers import answer_summary, citation_chip_label


def _select_chunk(chunk: Document) -> None:
    st.session_state.selected_chunk = chunk


def _close_preview() -> None:
    st.session_state.selected_chunk = None


def render_answer_extras(message: dict[str, Any], *, key_prefix: str) -> None:
    """Numbered source chips (they open the preview pane) + a plain-language summary."""
    chunks = message.get("chunks") or []
    if chunks:
        with st.container(horizontal=True, horizontal_alignment="left", key=f"sources_{key_prefix}"):
            for index, chunk in enumerate(chunks, start=1):
                st.button(
                    citation_chip_label(index, chunk),
                    key=f"{key_prefix}_source_{index}",
                    on_click=_select_chunk,
                    args=(chunk,),
                )
    with st.expander("How I answered this"):
        st.caption(
            answer_summary(
                chunks,
                question=message["question"],
                search_question=message["search_question"],
            )
        )


def render_preview_pane() -> None:
    chunk = st.session_state.selected_chunk
    if chunk is None:
        return
    with st.container(border=True, key="preview_pane"):
        st.markdown(f"**Preview — {chunk.metadata['source']}, chunk {chunk.metadata['chunk']}**")
        st.code(chunk.page_content, language=None, wrap_lines=True)
        st.button("Close preview", key="close_preview", on_click=_close_preview)


def render_trace_panel(message: dict[str, Any]) -> None:
    """Developer trace: what was searched, what came back, what the model received."""
    with st.expander("Developer trace — retrieval", expanded=False):
        search_question = message["search_question"]
        if search_question is None:
            st.info("RAG was off — no retrieval ran.")
            return
        st.markdown(f"**Question:** {message['question']}")
        st.markdown(f"**Searched for:** {search_question}")
        st.markdown(
            f"**Settings:** top-k `{message['top_k']}` · temperature `{message['temperature']}`"
        )
        for rank, chunk in enumerate(message["chunks"], start=1):
            st.markdown(
                f"- rank **{rank}** · `{chunk.metadata['source']}` · chunk {chunk.metadata['chunk']}"
            )
        st.markdown("**Prompt context** (`format_context` output):")
        st.code(format_context(message["chunks"]), language=None, wrap_lines=True)


def render_agent_trace_panel(message: dict[str, Any]) -> None:
    """Show model-turn decisions and each tool call's arguments, outcome, and duration."""
    # Step 11: Present the agent's decisions and bounded tool results for debugging.
    with st.expander("Developer trace — agent", expanded=False):
        st.markdown(f"**Run status:** `{message['agent_status']}`")
        if message.get("agent_error"):
            st.caption(message["agent_error"])
        for turn in message.get("agent_trace", []):
            st.markdown(
                f"**Model turn {turn.turn}:** `{turn.decision}` · "
                f"{turn.duration_ms:.2f} ms"
            )
            for call in turn.tools:
                with st.expander(
                    f"{call.name} · {call.status} · {call.duration_ms:.2f} ms",
                    expanded=False,
                ):
                    st.markdown("**Arguments**")
                    st.json(call.arguments)
                    st.markdown("**Result**")
                    st.code(
                        json.dumps(call.result, ensure_ascii=False, indent=2, default=str),
                        language="json",
                        wrap_lines=True,
                    )


def render_team_trace_panel(message: dict[str, Any]) -> None:
    """Show Session 5 LangGraph team steps (agent, decision, tool)."""
    with st.expander("Developer trace — team (LangGraph)", expanded=False):
        st.markdown(
            f"**Team steps:** `{message.get('team_steps', 0)}` · "
            f"stopped `{message.get('team_stopped', False)}` · "
            f"had_evidence `{message.get('team_had_evidence', False)}`"
        )
        for row in message.get("team_trace") or []:
            agent = row.get("agent") or "?"
            decision = row.get("decision") or "?"
            tool = row.get("tool")
            ms = row.get("ms")
            header = f"**{agent}** · `{decision}`"
            if tool:
                header += f" · `{tool}`"
            if ms is not None:
                header += f" · {ms} ms"
            st.markdown(header)
            if row.get("args") is not None:
                st.json(row.get("args"))
            summary = row.get("result_summary")
            if summary:
                st.caption(str(summary)[:500])

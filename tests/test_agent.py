"""Session 4 agent: offline tests for tool safety and the explicit Gemini loop."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types
from langchain_core.tools import StructuredTool

from src.agents import agent, tools


# Test helpers and regressions for agent steps 1-3: LangChain tools and evidence.
def _langchain_tool(function):
    return StructuredTool.from_function(
        func=function,
        name="search_documents",
        description="Test document search tool.",
    )


def _function_response(name, arguments, thought_signature=None):
    part = types.Part(
        function_call=types.FunctionCall(name=name, args=arguments),
        thought_signature=thought_signature,
    )
    content = types.Content(role="model", parts=[part])
    return SimpleNamespace(
        text=None,
        candidates=[SimpleNamespace(content=content)],
    )


def _agent_with_responses(monkeypatch, responses):
    requests = []

    class FakeModels:
        def generate_content(self, **kwargs):
            requests.append({**kwargs, "contents": list(kwargs["contents"])})
            return next(responses)

    monkeypatch.setattr(agent, "get_client", lambda: SimpleNamespace(models=FakeModels()))
    return requests


def test_truncate_payload_respects_budget_and_marks_preview():
    result = tools.truncate_payload({"content": "x" * 100}, max_chars=60)

    assert result["truncated"] is True
    assert len(json.dumps(result, ensure_ascii=False)) <= 60


# Agent steps 5-9: manual model loop, tool validation, evidence gate, and trace.
def test_search_documents_validates_limits(monkeypatch):
    def retrieve(query, k):
        assert query == "topic" and k == 4
        return []

    monkeypatch.setattr(tools.rag, "retrieve", retrieve)

    with pytest.raises(ValueError, match="between 1 and"):
        tools.search_documents("topic", limit=tools.MAX_SEARCH_RESULTS + 1)

    assert tools.search_documents("  topic  ") == []
    with pytest.raises(ValueError, match="must not be empty"):
        tools.search_documents(" ")


def test_search_documents_omits_low_relevance_results(monkeypatch):
    def retrieve(query, k):
        assert query == "solar" and k == 4
        return [
            {
                "id": "unrelated",
                "type": "text",
                "page": 1,
                "score": tools.MIN_EVIDENCE_SCORE - 0.01,
                "doc": {"type": "text", "content": "unrelated"},
            },
            {
                "id": "relevant",
                "type": "text",
                "page": 2,
                "score": tools.MIN_EVIDENCE_SCORE,
                "doc": {"type": "text", "content": "solar output"},
            },
        ]

    monkeypatch.setattr(
        tools.rag,
        "retrieve",
        retrieve,
    )

    assert [hit["id"] for hit in tools.search_documents("solar")] == ["relevant"]


def test_tool_arguments_reject_unknown_and_wrong_types():
    with pytest.raises(ValueError, match="Unexpected argument"):
        tools.validate_tool_arguments("search_documents", {"query": "solar", "path": "x"})
    with pytest.raises(ValueError, match="must be a int"):
        tools.validate_tool_arguments("get_table", {"page": True})
    with pytest.raises(ValueError, match="Unknown tool"):
        tools.validate_tool_arguments("unknown", {})


def test_agent_loads_separate_markdown_skills_into_system_prompt():
    assert "Use this skill when the learner asks to study" in agent.AGENT_SYSTEM_PROMPT
    assert "Use this skill when the learner asks for a page or document summary" in (
        agent.AGENT_SYSTEM_PROMPT
    )
    assert "For quiz requests, `generate_quiz` returns evidence" in agent.AGENT_SYSTEM_PROMPT
    assert "call `summarize_page` to collect its text chunks" in agent.AGENT_SYSTEM_PROMPT
    assert set(agent.SKILL_INSTRUCTIONS) == {
        "study_coach",
        "document_summarization",
    }
    assert set(agent.TOOL_IMPLS).isdisjoint(agent.SKILL_INSTRUCTIONS)


def test_get_table_and_describe_figure_read_matching_page(tmp_path, monkeypatch):
    docstore = tmp_path / "docstore.json"
    docstore.write_text(
        '{"table-id":{"type":"table","page":2,"content":"values"},'
        '"figure-id":{"type":"image","page":2,"summary":"chart"},'
        '"other-page":{"type":"table","page":3,"content":"other"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(tools, "STORAGE", tmp_path)

    assert tools.get_table(2)["tables"] == [
        {"id": "table-id", "caption": "", "content": "values"}
    ]
    assert tools.describe_figure(2)["figures"] == [
        {"id": "figure-id", "caption": "", "description": "chart"}
    ]


def test_summary_tool_returns_page_text_table_figure_and_chunks(tmp_path, monkeypatch):
    docstore = tmp_path / "docstore.json"
    docstore.write_text(
        '{"p1-chunk-1":{"type":"text","page":1,"content":"page text"},'
        '"p1-table-1":{"type":"table","page":1,"content":"table values"},'
        '"p1-image-1":{"type":"image","page":1,"summary":"figure details"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(tools, "STORAGE", tmp_path)

    result = tools.summarize_page(1)

    assert {item["type"] for item in result["evidence"]} == {"text", "table", "image"}
    assert {item["id"] for item in result["evidence"]} == {
        "p1-chunk-1",
        "p1-table-1",
        "p1-image-1",
    }


def test_quiz_tool_returns_search_and_table_evidence_without_generating(monkeypatch):
    calls = []

    def retrieve(query, k, only=None, use_clip=False):
        calls.append((query, k, only, use_clip))
        kind = "table" if only == ["table"] else "text"
        doc_id = f"{kind}-id"
        return [
            {
                "id": doc_id,
                "type": kind,
                "page": 2,
                "score": 0.8,
                "doc": {"type": kind, "content": f"{kind} evidence"},
            }
        ]

    monkeypatch.setattr(tools.rag, "retrieve", retrieve)

    result = tools.generate_quiz("solar output", number_of_questions=2)

    assert calls == [
        ("solar output", 4, None, False),
        ("solar output", 4, ["table"], False),
    ]
    assert result["number_of_questions"] == 2
    assert {item["id"] for item in result["evidence"]} == {"text-id", "table-id"}


def test_run_agent_executes_tool_and_preserves_original_content_signature(monkeypatch):
    signature = b"session4-signature"
    tool_response = _function_response(
        "search_documents",
        {"query": "solar output", "limit": 1},
        thought_signature=signature,
    )
    final_response = SimpleNamespace(text="Solar peaks in Q3.")
    requests = _agent_with_responses(monkeypatch, iter([tool_response, final_response]))

    def fake_search(query: str, limit: int = 4):
        return [
            {
                "id": "p2-image-1",
                "text": f"Solar peaks in Q3. Query: {query}",
                "limit": limit,
            }
        ]

    monkeypatch.setitem(
        agent.TOOL_IMPLS,
        "search_documents",
        _langchain_tool(fake_search),
    )

    result = agent.run_agent(
        [{"role": "user", "content": "Tell me about solar."}],
        "When was it highest?",
    )

    assert result.status == "completed"
    assert result.answer == "Solar peaks in Q3."
    assert len(requests) == 2
    assert requests[0]["config"].automatic_function_calling.disable is True
    assert requests[0]["contents"][-1].parts[0].text == "When was it highest?"
    model_content = tool_response.candidates[0].content
    assert requests[1]["contents"][-2] is model_content
    assert requests[1]["contents"][-2].parts[0].thought_signature == signature
    tool_turn = requests[1]["contents"][-1]
    assert tool_turn.role == "user"
    assert tool_turn.parts[0].function_response.name == "search_documents"
    assert tool_turn.parts[0].function_response.response["result"][0]["id"] == "p2-image-1"
    assert result.trace[0].decision == "tool_calls"
    assert result.trace[0].tools[0].arguments["query"] == "solar output"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("not_a_tool", {}),
        ("search_documents", {"unexpected": True}),
    ],
)
def test_run_agent_returns_structured_unknown_and_invalid_tool_results(
    monkeypatch, name, arguments
):
    tool_response = _function_response(name, arguments)
    final_response = SimpleNamespace(text="I found no supporting material.")
    requests = _agent_with_responses(monkeypatch, iter([tool_response, final_response]))

    result = agent.run_agent([], "Find evidence.")

    assert result.status == "completed"
    assert result.answer == agent.NO_EVIDENCE_ANSWER
    tool_result = requests[1]["contents"][-1].parts[0].function_response.response["result"]
    assert "error" in tool_result


def test_run_agent_blocks_repeated_identical_calls(monkeypatch):
    call = {"query": "solar output"}
    repeated = _function_response("search_documents", call)
    final_response = SimpleNamespace(text="Solar peaks in Q3.")
    requests = _agent_with_responses(
        monkeypatch, iter([repeated, repeated, final_response])
    )
    executions = []

    def search(query: str, limit: int = 4):
        executions.append({"query": query, "limit": limit})
        return [{"id": "p2-image-1", "text": "Solar peaks in Q3."}]

    monkeypatch.setitem(agent.TOOL_IMPLS, "search_documents", _langchain_tool(search))

    result = agent.run_agent([], "When was solar highest?")

    assert result.status == "completed"
    assert result.answer == "Solar peaks in Q3."
    assert len(executions) == 1
    repeated_result = requests[2]["contents"][-1].parts[0].function_response.response["result"]
    assert repeated_result["error"]["message"] == "Repeated identical tool call blocked."
    assert result.trace[1].tools[0].status == "duplicate"


def test_run_agent_returns_tool_exceptions_as_structured_errors(monkeypatch):
    tool_response = _function_response(
        "search_documents",
        {"query": "solar output"},
    )
    final_response = SimpleNamespace(text="Unsupported answer.")
    requests = _agent_with_responses(
        monkeypatch, iter([tool_response, final_response])
    )

    def failing_search(query: str, limit: int = 4):
        raise RuntimeError(f"embedding provider unavailable for {query} (limit {limit})")

    monkeypatch.setitem(
        agent.TOOL_IMPLS, "search_documents", _langchain_tool(failing_search)
    )
    result = agent.run_agent([], "When was solar highest?")

    tool_result = requests[1]["contents"][-1].parts[0].function_response.response["result"]
    assert result.status == "completed"
    assert result.answer == agent.NO_EVIDENCE_ANSWER
    assert tool_result["error"]["type"] == "RuntimeError"
    assert result.trace[0].tools[0].status == "error"


def test_run_agent_enforces_no_evidence_answer(monkeypatch):
    requests = _agent_with_responses(
        monkeypatch, iter([SimpleNamespace(text="An unsupported confident answer.")])
    )

    result = agent.run_agent([], "What is in this document?")

    assert result.status == "completed"
    assert result.answer == agent.NO_EVIDENCE_ANSWER
    assert requests


def test_provider_failure_is_distinct_from_step_limit(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["contents"]
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(agent, "get_client", lambda: SimpleNamespace(models=FakeModels()))

    result = agent.run_agent([], "Question")

    assert result.status == "provider_error"
    assert "provider unavailable" in result.error
    assert result.status != "step_limit"


def test_run_agent_returns_step_limit_result(monkeypatch):
    response = _function_response("search_documents", {"query": "topic"})
    requests = _agent_with_responses(monkeypatch, iter([response, response]))
    def no_search(query: str, limit: int = 4):
        assert query == "topic" and limit == 4
        return []

    monkeypatch.setitem(agent.TOOL_IMPLS, "search_documents", _langchain_tool(no_search))
    monkeypatch.setattr(agent, "MAX_AGENT_STEPS", 2)

    result = agent.run_agent([], "Search the document")

    assert result.status == "step_limit"
    assert result.answer == agent.NO_EVIDENCE_ANSWER
    assert "2-turn limit" in result.error
    assert len(requests) == 2


# Agent steps 9-10: render Agent mode and the LangChain tool trace in the UI.
def test_app_agent_mode_runs_agent_and_renders_its_trace(monkeypatch):
    from streamlit.testing.v1 import AppTest

    calls = []

    def fake_run_agent(history, question):
        calls.append((history, question))
        return agent.AgentRunResult(
            status="completed",
            answer="Agent test answer.",
            trace=[
                agent.AgentTurnTrace(
                    turn=1,
                    decision="tool_calls",
                    duration_ms=2.0,
                    tools=[
                        agent.ToolCallTrace(
                            name="search_documents",
                            arguments={"query": question},
                            status="ok",
                            duration_ms=1.0,
                            result=[{"id": "test-doc", "text": "test evidence"}],
                        )
                    ],
                )
            ],
        )

    monkeypatch.setattr(agent, "run_agent", fake_run_agent)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(
        timeout=30
    )
    next(toggle for toggle in app.toggle if toggle.label == "Agent mode (Session 4)").set_value(True)
    next(toggle for toggle in app.toggle if toggle.label == "Developer trace").set_value(True)
    app.chat_input[0].set_value("Test agent mode")
    app.run(timeout=30)

    assert not app.exception
    assert calls == [([], "Test agent mode")]
    assert any(item.value == "Agent test answer." for item in app.markdown)
    assert any("Developer trace" in item.label for item in app.expander)

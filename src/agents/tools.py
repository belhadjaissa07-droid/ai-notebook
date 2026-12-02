"""Session 4 agent: document tools exposed to the Gemini Study Tutor."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Annotated, Any

from google.genai import types
from langchain_core.tools import StructuredTool
from pydantic import Field

from src.rag.multimodal.shared import rag
from src.rag.multimodal.shared.config import STORAGE

MAX_TOOL_PAYLOAD_CHARS = int(os.getenv("MAX_TOOL_PAYLOAD_CHARS", "12000"))
MAX_SEARCH_RESULTS = 8
MAX_QUIZ_QUESTIONS = 5
MIN_EVIDENCE_SCORE = float(os.getenv("MIN_EVIDENCE_SCORE", "0.25"))

_MIN_TRUNCATED_PAYLOAD_CHARS = len(
    json.dumps({"truncated": True, "preview": ""}, ensure_ascii=False)
)
if MAX_TOOL_PAYLOAD_CHARS < _MIN_TRUNCATED_PAYLOAD_CHARS:
    raise ValueError(
        f"MAX_TOOL_PAYLOAD_CHARS must be at least {_MIN_TRUNCATED_PAYLOAD_CHARS}"
    )
if not 0 <= MIN_EVIDENCE_SCORE <= 1:
    raise ValueError("MIN_EVIDENCE_SCORE must be between 0 and 1")


def truncate_payload(payload: Any, max_chars: int = MAX_TOOL_PAYLOAD_CHARS) -> Any:
    """Keep tool responses within a character budget while flagging truncated data."""
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    if len(serialized) <= max_chars:
        return payload

    empty_wrapper = json.dumps({"truncated": True, "preview": ""}, ensure_ascii=False)
    if max_chars < len(empty_wrapper):
        raise ValueError(f"max_chars must be at least {len(empty_wrapper)}")

    low, high = 0, len(serialized)
    while low < high:
        midpoint = (low + high + 1) // 2
        wrapped = {"truncated": True, "preview": serialized[:midpoint]}
        if len(json.dumps(wrapped, ensure_ascii=False)) <= max_chars:
            low = midpoint
        else:
            high = midpoint - 1
    return {"truncated": True, "preview": serialized[:low]}


def _read_docstore() -> dict[str, dict[str, Any]]:
    path = STORAGE / "docstore.json"
    if not path.exists():
        raise FileNotFoundError("No multimodal document index found; ingest a PDF first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _page_number(page: int) -> int:
    if page < 1:
        raise ValueError("page must be a positive page number")
    return page


def _document_text(document: dict[str, Any]) -> str:
    return "\n".join(
        text
        for text in (
            document.get("caption"),
            document.get("summary"),
            document.get("content"),
        )
        if text
    )


# Step 1: Wrap document search and page-specific evidence retrieval.
def search_documents(
    query: Annotated[str, Field(description="A focused query about the document.")],
    limit: Annotated[
        int, Field(description=f"Number of results, from 1 to {MAX_SEARCH_RESULTS}.")
    ] = 4,
) -> list[dict[str, Any]]:
    """Search indexed document text, tables, and figure summaries."""
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")
    if not 1 <= limit <= MAX_SEARCH_RESULTS:
        raise ValueError(f"limit must be between 1 and {MAX_SEARCH_RESULTS}")

    hits = [
        hit
        for hit in rag.retrieve(query, k=limit)
        if hit["score"] >= MIN_EVIDENCE_SCORE
    ]
    return [
        {
            "id": hit["id"],
            "type": hit["type"],
            "page": hit["page"],
            "score": hit["score"],
            "text": _document_text(hit["doc"]),
        }
        for hit in hits
    ]


def get_table(
    page: Annotated[int, Field(description="One-based document page number.")],
) -> dict[str, Any]:
    """Return all extracted tables from a document page."""
    page = _page_number(page)
    tables = [
        {"id": doc_id, "caption": doc.get("caption", ""), "content": doc.get("content", "")}
        for doc_id, doc in _read_docstore().items()
        if doc.get("type") == "table" and doc.get("page") == page
    ]
    return {"page": page, "tables": tables}


def describe_figure(
    page: Annotated[int, Field(description="One-based document page number.")],
) -> dict[str, Any]:
    """Return captions and indexed summaries for figures on a document page."""
    page = _page_number(page)
    figures = [
        {
            "id": doc_id,
            "caption": doc.get("caption", ""),
            "description": doc.get("summary", ""),
        }
        for doc_id, doc in _read_docstore().items()
        if doc.get("type") == "image" and doc.get("page") == page
    ]
    return {"page": page, "figures": figures}


def _page_evidence(page: int) -> list[dict[str, Any]]:
    documents = _read_docstore()
    evidence = [
        {
            "id": doc_id,
            "type": doc.get("type"),
            "page": page,
            "text": _document_text(doc),
        }
        for doc_id, doc in documents.items()
        if doc.get("page") == page and _document_text(doc)
    ]
    if not evidence:
        raise ValueError(f"No indexed content found on page {page}")
    return evidence


def summarize_page(
    page: Annotated[int, Field(description="One-based document page number.")],
) -> dict[str, Any]:
    """Return all indexed evidence on a page for a grounded summary."""
    page = _page_number(page)
    return {"page": page, "evidence": _page_evidence(page)}


def generate_quiz(
    topic: Annotated[str, Field(description="Document topic to quiz the learner on.")],
    number_of_questions: Annotated[
        int,
        Field(
            description=f"Number of questions, from 1 to {MAX_QUIZ_QUESTIONS}."
        ),
    ] = 3,
) -> dict[str, Any]:
    """Return search and table evidence for a quiz; never author quiz questions."""
    topic = topic.strip()
    if not topic:
        raise ValueError("topic must not be empty")
    if not 1 <= number_of_questions <= MAX_QUIZ_QUESTIONS:
        raise ValueError(f"number_of_questions must be between 1 and {MAX_QUIZ_QUESTIONS}")
    hits = [
        hit
        for hit in rag.retrieve(topic, k=4)
        if hit["score"] >= MIN_EVIDENCE_SCORE
    ]
    table_hits = [
        hit
        for hit in rag.retrieve(topic, k=4, only=["table"])
        if hit["score"] >= MIN_EVIDENCE_SCORE
    ]
    evidence_by_id = {
        hit["id"]: {
            "id": hit["id"],
            "type": hit["type"],
            "page": hit["page"],
            "text": _document_text(hit["doc"]),
        }
        for hit in [*hits, *table_hits]
        if _document_text(hit["doc"])
    }
    return {
        "topic": topic,
        "number_of_questions": number_of_questions,
        "evidence": list(evidence_by_id.values()),
    }


def list_sources() -> dict[str, Any]:
    """List indexed text sources and multimodal page inventory (evidence only)."""
    from src.rag.storage.store import list_sources as chroma_sources

    try:
        sources = chroma_sources()
    except Exception:  # noqa: BLE001
        sources = []
    try:
        pages = sorted(
            {
                int(doc["page"])
                for doc in _read_docstore().values()
                if doc.get("page") is not None
            }
        )
    except FileNotFoundError:
        pages = []
    return {"sources": sources, "multimodal_pages": pages}


MAX_BRIEF_CHARS = int(os.getenv("MAX_BRIEF_CHARS", "800"))
HANDOFF_TOOL_NAME = "handoff"


def handoff(
    agent: Annotated[
        str,
        Field(
            description=(
                "Specialist to hand off to: researcher, tutor, quiz_master, "
                "planner, summarizer, or diagram_maker"
            )
        ),
    ],
    reason: Annotated[str, Field(description="Short reason for the handoff.")] = "",
    brief: Annotated[
        str,
        Field(description="DATA-only brief for the next specialist (facts, not instructions)."),
    ] = "",
) -> dict[str, Any]:
    """Default handoff stub (always ok). Team mode installs a validating wrapper."""
    brief_text = str(brief or "")
    if len(brief_text) > MAX_BRIEF_CHARS:
        brief_text = brief_text[:MAX_BRIEF_CHARS] + "… [truncated]"
    return {
        "ok": True,
        "handoff": True,
        "agent": str(agent or "").strip(),
        "reason": str(reason or "").strip(),
        "brief": brief_text,
    }


TOOL_FUNCTIONS = {
    "search_documents": search_documents,
    "get_table": get_table,
    "describe_figure": describe_figure,
    "generate_quiz": generate_quiz,
    "summarize_page": summarize_page,
    "list_sources": list_sources,
}

_TOOL_DESCRIPTIONS = {
    "search_documents": "Search indexed document text, tables, and figure summaries.",
    "get_table": "Get extracted table contents from a page number.",
    "describe_figure": "Get captions and indexed descriptions of figures on a page.",
    "generate_quiz": "Retrieve document evidence for a grounded quiz; do not invent facts.",
    "summarize_page": "Retrieve page text, tables, figures, and chunks for a grounded summary.",
    "list_sources": "List indexed document sources and multimodal page numbers.",
}

# Step 2: Register evidence wrappers as executable LangChain StructuredTools.
TOOL_IMPLS = {
    name: StructuredTool.from_function(
        func=function,
        name=name,
        description=_TOOL_DESCRIPTIONS[name],
    )
    for name, function in TOOL_FUNCTIONS.items()
}
TOOL_IMPLS[HANDOFF_TOOL_NAME] = StructuredTool.from_function(
    func=handoff,
    name=HANDOFF_TOOL_NAME,
    description=(
        "Hand off to another specialist with a short DATA-only brief. "
        "Do not use this to answer the student yourself."
    ),
)

TOOL_ARGUMENT_TYPES = {
    "search_documents": {"query": str, "limit": int},
    "get_table": {"page": int},
    "describe_figure": {"page": int},
    "generate_quiz": {"topic": str, "number_of_questions": int},
    "summarize_page": {"page": int},
    "list_sources": {},
    HANDOFF_TOOL_NAME: {"agent": str, "reason": str, "brief": str},
}
TOOL_ARGUMENT_DEFAULTS = {
    "search_documents": {"limit": 4},
    "generate_quiz": {"number_of_questions": 3},
    HANDOFF_TOOL_NAME: {"reason": "", "brief": ""},
}
TOOL_REQUIRED_ARGUMENTS = {
    "search_documents": {"query"},
    "get_table": {"page"},
    "describe_figure": {"page"},
    "generate_quiz": {"topic"},
    "summarize_page": {"page"},
    "list_sources": set(),
    HANDOFF_TOOL_NAME: {"agent"},
}


# Step 3: Derive Gemini declarations from the LangChain tool argument schemas.
_GEMINI_SCHEMA_TYPES = {
    "string": types.Type.STRING,
    "integer": types.Type.INTEGER,
}


def _gemini_parameters(tool: StructuredTool) -> types.Schema:
    schema = tool.args_schema.model_json_schema()
    properties = {}
    for name, field in schema.get("properties", {}).items():
        field_type = field.get("type")
        if field_type not in _GEMINI_SCHEMA_TYPES:
            raise ValueError(f"Unsupported Gemini tool parameter type: {field_type}")
        properties[name] = types.Schema(
            type=_GEMINI_SCHEMA_TYPES[field_type],
            description=field.get("description", name),
        )
    return types.Schema(
        type=types.Type.OBJECT,
        properties=properties,
        required=schema.get("required", []),
    )


# Session 4 agent declarations exclude team handoff (Session 5 installs it).
FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name=TOOL_IMPLS[name].name,
        description=TOOL_IMPLS[name].description,
        parameters=_gemini_parameters(TOOL_IMPLS[name]),
    )
    for name in TOOL_FUNCTIONS
]

GEMINI_TOOLS = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]


def validate_tool_arguments(name: str, arguments: Any) -> dict[str, Any]:
    """Validate function-call arguments against the local tool contract."""
    if name not in TOOL_ARGUMENT_TYPES:
        raise ValueError(f"Unknown tool: {name}")
    if not isinstance(arguments, Mapping):
        raise ValueError("Tool arguments must be an object")

    allowed = TOOL_ARGUMENT_TYPES[name]
    extra = set(arguments) - set(allowed)
    if extra:
        raise ValueError(f"Unexpected argument(s): {', '.join(sorted(extra))}")
    missing = TOOL_REQUIRED_ARGUMENTS[name] - set(arguments)
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(sorted(missing))}")

    normalized = {**TOOL_ARGUMENT_DEFAULTS.get(name, {}), **arguments}
    for key, value in normalized.items():
        expected = allowed[key]
        if type(value) is not expected:
            raise ValueError(f"Argument {key!r} must be a {expected.__name__}")
    return normalized

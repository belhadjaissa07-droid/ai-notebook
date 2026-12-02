# AI Notebook — Study Tutor (Session 4)

A Streamlit Study Tutor that answers from **your documents** with RAG
(Retrieval-Augmented Generation), built on Google Gemini, LangChain and Chroma.

## Features

- Session 1: chat history, system prompt, temperature, streaming
- Session 2: upload `.txt` notes (a sample linear-algebra course is in `data/sample_docs/`), chunk them, embed them,
  store them in Chroma, and get grounded answers with numbered sources
- Follow-up questions are rewritten into standalone questions before searching
- Three chunking strategies to compare: Character, Recursive, Agentic (LLM)
- Source chips open a preview of the exact chunk the answer used
- Developer trace shows the search question, the retrieved chunks and the prompt context
- Session 4: optional tool-using agent mode with LangChain tools, grounded answers, safety limits, and a developer trace
- Session 5: **Team mode** — LangGraph orchestrator + specialists (LangChain tool-calling), fixed handoff table, team trace

- Session 3:Multimodal RAG improves performance by using diverse data sources, enabling better understanding and more accurate responses.
  - Enhances contextual understanding by combining textual and non textual data.
  - Improves content generation with richer, more relevant and engaging outputs.
  - Increases accuracy by retrieving and using information from multiple sources

## Setup

Full steps for Windows, macOS and Linux, with or without a virtual environment, are in
[SETUP.md](SETUP.md). The short version:

```bash
python3 -m venv venv
source venv/bin/activate        # fish: source venv/bin/activate.fish
pip install -r requirements.txt
cp .env.example .env            # then set GEMINI_API_KEY
```

## Run

```bash
streamlit run app.py
```

Upload the four files of `data/sample_docs/` in the UI, then ask a question.
Run the offline tests (no API key needed) with `pytest`.

## Layout

```text
app.py                  Streamlit UI
src/llm/chat.py         Session 1: Gemini chat + streaming (used when RAG is off)
src/ui/theme.py         Dark theme CSS
src/ui/components.py    Source chips, preview pane, developer trace
src/ui/helpers.py       Small pure UI helpers (unit tested)
src/agents/
  agent.py              Session 4: manual Gemini loop with safety and tracing
  tools.py              Session 4–5: LangChain document tools + team handoff
  team/                 Session 5: LangGraph team (prompts, specialists, graph)
docs/session-5.md       Learner guide for the multi-agent team
src/rag/
  1_ingestion_pipeline.py                Step 1  load_documents (uploaded files), split_documents, create_vector_store
  2_retrieval_pipeline.py                Step 2  retrieve
  3_answer_generation.py                 Step 3  build_augmented_prompt, generate_answer
  4_history_aware_generation.py          Step 4  build_standalone_question, ask_question
  5_recursive_character_text_splitter.py Step 5  split_documents_recursively
  7_agentic_chunking.py                  Step 7  split_documents_agentically
  shared/                                config.py (settings), models.py (Gemini via LangChain), messages.py
  storage/                               store.py (Chroma: open, list, count, delete)
data/sample_docs/       Sample course (4 chapters on matrices, French)
docs/session-2.md       Learner guide for this session
```

## Session 4 — Tool-using Study Tutor Agent

The optional Agent mode in the Streamlit app uses LangChain `StructuredTool` wrappers
for document search, tables, figures, quizzes, and page evidence. Gemini selects tools,
while the app validates and runs each call manually. The agent preserves Gemini's
original function-call content, blocks repeated calls, bounds tool payloads, and uses
`I couldn't find that in your documents.` when retrieval yields no relevant evidence.

The quiz and page-summary tools return evidence only; Gemini composes the final response
from that evidence. Agent mode uses the multimodal PDF index, so create it before asking
questions:

The agent also loads two Session 4 Markdown skills from `src/agents/skills/`:
`study_coach.md` guides evidence-backed study and quiz responses, while
`document_summarization.md` guides page and document summaries. They instruct Gemini
how to use the existing evidence tools; they are not separately callable tools.

```bash
python src/rag/multimodal/0_make_sample_pdf.py
python src/rag/multimodal/1_parse_pdf.py
python src/rag/multimodal/2_caption_images.py
python src/rag/multimodal/4_mm_ingestion_pipeline.py
streamlit run app.py
```

In the app, open **Advanced**, enable **Agent mode (Session 4)**, and enable **Developer
trace** to inspect model turns, tool decisions, arguments, results, and timings.

Optional agent settings go in `.env`:

```dotenv
MAX_AGENT_STEPS=8
MAX_TOOL_PAYLOAD_CHARS=12000
MIN_EVIDENCE_SCORE=0.25
```

Run the offline agent and application tests with `pytest -q`. The eight-case live
evaluation makes Gemini API calls and requires the prepared multimodal index:

```bash
python tests/run_session4_eval.py
```

List the evaluation cases without calling Gemini with `python tests/run_session4_eval.py --list`.

## Multimodal RAG Study Tutor (branch `feature/multimodal-rag`)

`src/rag/multimodal/` = numbered lesson scripts + `shared/` (the code they all use).
Search the summary, send the original.

| Step | Script                             | Idea                                            | Code it leans on                           |
| ---- | ---------------------------------- | ----------------------------------------------- | ------------------------------------------ |
| 0    | `0_make_sample_pdf.py`             | PDF whose answers live in charts and a table    | -                                          |
| 1    | `1_parse_pdf.py`                   | text / table / image / vector figure + captions | -                                          |
| 2    | `2_caption_images.py`              | vision LLM writes searchable summaries          | `shared/config.py` (ask)                   |
| 3    | `3_clip_joint_embedding.py`        | one vector space for text and images            | `shared/rag.py` (clip)                     |
| 4    | `4_mm_ingestion_pipeline.py`       | multi-vector index                              | `shared/rag.py` (index)                    |
| 5    | `5_mm_retrieval_pipeline.py`       | filters + rank fusion                           | `shared/rag.py` (retrieve, rrf)            |
| 6    | `6_mm_answer_generation.py`        | text + image prompt, 3 modes                    | `shared/rag.py` (parts), `shared/tutor.py` |
| 7    | `7_mm_history_aware_generation.py` | tutor chat, image questions, /quiz              | `shared/tutor.py`                          |
| 8    | `scripts/1_Multimodal_RAG.py`      | Streamlit Study Tutor page                      | `shared/tutor.py`                          |

The multimodal dependencies are already in `requirements.txt` (`sentence-transformers`,
which pulls in torch, is only needed for step 3 and the `--clip` flags). Set `GEMINI_API_KEY`
in `.env`. A prebuilt index is committed in `src/rag/storage/multimodal/`, so you can skip
straight to steps 6-8 or rebuild it with steps 0-4.

Run the page with `streamlit run scripts/1_Multimodal_RAG.py` and the tests with
`pytest tests/test_multimodal.py -v`. Each script's docstring has its own `Run:` line.

# HR Policy Assistant (Agentic RAG)

An internal assistant that answers employees' HR questions from **private company documents first**, checks whether its evidence is good enough, falls back to **web search** only when needed, rewrites weak queries and retries, and **admits when it doesn't know**. Every answer shows its source, citations and the agent's full decision path.

Built with **LangGraph, FastAPI, Google Gemini, HuggingFace embeddings, Pinecone, Tavily, SQLite and Docker**, and runs entirely on **free tiers**.

> Learning project, based on [entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot](https://github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot) and reworked step by step with a free stack and several reliability and security improvements.

![Chat page showing one answer from company documents and one from web search, with its sources and decision steps](docs/screenshot.png)

---

## Table of contents
1. [The problem](#1-the-problem)
2. [How it works](#2-how-it-works)
3. [Tech stack](#3-tech-stack)
4. [Project structure](#4-project-structure)
5. [Getting started (local)](#5-getting-started-local)
6. [Running with Docker](#6-running-with-docker)
7. [Using the app](#7-using-the-app)
8. [API reference](#8-api-reference)
9. [Configuration](#9-configuration)
10. [Demo scenarios](#10-demo-scenarios)
11. [Design decisions](#11-design-decisions)
12. [Troubleshooting](#12-troubleshooting)
13. [Roadmap](#13-roadmap)
14. [License and credits](#14-license-and-credits)

---

## 1. The problem

**YYY Company** (fictional) keeps its HR rules in many documents: leave policy, remote work policy, benefits and payroll guide, code of conduct. Employees can't find answers, so they send HR the same questions again and again.

A plain chatbot doesn't solve this:
- it **invents** company policy it was never trained on;
- internal documents are **incomplete** (for example the current legal minimum wage);
- users can't tell **where** an answer came from.

**Goal:** an assistant that
1. searches trusted private knowledge first,
2. checks whether the retrieved evidence actually answers the question,
3. uses the public web only as a labeled fallback,
4. rewrites weak queries and retries, with a limit,
5. says "insufficient evidence" instead of guessing,
6. shows its decision path for transparency and debugging,
7. lets admins add new documents without code changes.

---

## 2. How it works

### Architecture

```text
 Employee (browser)
       │  HTML / CSS / JavaScript chat page
       ▼
 FastAPI ── /api/chat · /api/ingest (admin) · /api/audit (admin) · /api/health
       │
       ▼
 chat.answer_question() ─────────────────▶ Audit log (SQLite)
       │
       ▼
 LangGraph agent ──▶ Gemini      (route · grade · rewrite · answer)
       │        ├──▶ Pinecone    (private company documents, MiniLM vectors)
       │        └──▶ Tavily      (public web search, fallback only)
       ▼
 Answer + source badge + citations + trace
```

### The agent graph

```mermaid
flowchart TD
    START([START]) --> R[route_question]
    R -->|direct| D[direct_answer]
    R -->|kb| RK[retrieve_kb]
    RK --> GK[grade_kb]
    GK -->|good| AK[generate_from_kb]
    GK -->|weak| WS[search_web]
    WS --> GW[grade_web]
    GW -->|good| AW[generate_from_web]
    GW -->|weak + retries left| RW[rewrite_query]
    GW -->|weak + no retries| I[insufficient]
    RW --> RK
    D --> END([END])
    AK --> END
    AW --> END
    I --> END
```

**Plain RAG** follows one fixed path: `question → retrieve → answer`.
**This agent** looks at its state after each step and **decides what to do next**.

| Node | Job |
|---|---|
| `route_question` | Does this message need company knowledge (`kb`) or is it small talk (`direct`)? |
| `retrieve_kb` | Fetch the top-k most similar chunks from Pinecone |
| `grade_kb` | LLM judge: do these chunks contain the specific answer? (`good` / `weak`) |
| `search_web` | Tavily search when private knowledge is weak |
| `grade_web` | LLM judge for the web evidence |
| `rewrite_query` | Turn a vague question into a better search query, then retry from the KB |
| `generate_from_kb` / `generate_from_web` | Write a grounded answer, web answers clearly labeled as external |
| `direct_answer` | Friendly reply with no retrieval |
| `insufficient` | Fixed, honest message: no LLM call, nothing invented |

The loop is guarded by `MAX_RETRIES` (default `1`), plus LangGraph's built-in recursion limit.

---

## 3. Tech stack

| Layer | Technology | Role |
|---|---|---|
| Agent workflow | **LangGraph** | Shared state, nodes, conditional edges, retry loop |
| LLM | **Google Gemini** (Flash-Lite, free tier) | Routing, grading, rewriting, answering |
| Embeddings | **HuggingFace `all-MiniLM-L6-v2`** (runs locally) | Text → 384-dimension vectors |
| Vector database | **Pinecone** (free Starter plan) | Semantic search over company documents |
| Web search | **Tavily** (free plan) | Fallback for information the documents don't have |
| Document processing | LangChain loaders, `RecursiveCharacterTextSplitter`, `pypdf`, `python-docx` | Load PDF/TXT/MD/DOCX, split into chunks |
| API | **FastAPI** + Uvicorn | REST endpoints, validation, admin protection |
| Frontend | HTML, CSS, vanilla JavaScript | Chat UI, source badges, citations, trace, upload |
| Audit | **SQLite** | One row per question with route, grades, trace, latency |
| Configuration | Pydantic Settings + `.env` | Central, typed settings |
| Packaging | **Docker** + Docker Compose | Reproducible deployment |

---

## 4. Project structure

```text
HR-Policy-Assistant/
├── app/
│   ├── core/
│   │   └── config.py            # all settings, loaded from .env
│   ├── rag/
│   │   ├── state.py             # AgentState + RouteDecision / EvidenceGrade schemas
│   │   ├── llm.py               # get_llm(): the only place the LLM provider is chosen
│   │   ├── websearch.py         # get_web_search(): Tavily client
│   │   ├── vectorstore.py       # embeddings, Pinecone index, retriever, stable chunk IDs
│   │   └── workflow.py          # the LangGraph agent and run_agent()
│   ├── services/
│   │   ├── ingestion.py         # load files + chunk them
│   │   ├── audit.py             # SQLite audit log
│   │   └── chat.py              # answer_question() = agent + timing + audit
│   ├── api/
│   │   └── routes.py            # /api/health, /api/chat, /api/ingest, /api/audit
│   └── main.py                  # FastAPI app, startup, static files, UI route
├── data/
│   └── sample_kb/               # sample HR documents (leave, remote work, benefits, conduct)
├── docs/
│   └── screenshot.png           # image used in this README
├── templates/
│   └── index.html               # chat page
├── static/
│   ├── css/style.css
│   └── js/app.js
├── uploads/                     # documents uploaded by admins
├── ingest_sample_kb.py          # index the sample documents into Pinecone
├── run.py                       # start the dev server
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── LICENSE                      # Apache-2.0
├── NOTICE                       # credit to the original project
├── .env.example                 # template for .env
└── .env                         # your keys (never committed)
```

---

## 5. Getting started (local)

### Prerequisites
- Python **3.11**
- Free accounts and API keys:
  - **Google AI Studio**: https://aistudio.google.com (Gemini API key)
  - **Pinecone**: https://www.pinecone.io
  - **Tavily**: https://tavily.com

### 1. Clone and create a virtual environment
```bash
git clone <your-repo-url> HR-Policy-Assistant
cd HR-Policy-Assistant
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
Install the CPU-only build of PyTorch first (much smaller), then the rest:
```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 3. Create `.env`
Copy the template, then fill in your keys:
```bash
cp .env.example .env        # Windows cmd: copy .env.example .env
```
```env
GOOGLE_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite

PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=hr-policy-assistant
PINECONE_NAMESPACE=company-hr-kb

TAVILY_API_KEY=your_tavily_key

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

ADMIN_API_KEY=replace-with-a-long-random-value
```
Uploads and the audit endpoint stay **disabled** until `ADMIN_API_KEY` is set. Generate a strong key with:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
Google renames and retires Gemini models over time. If you get a `404 model not found` error, pick a current Flash or Flash-Lite model in Google AI Studio and update `GEMINI_MODEL`.

### 4. Index the sample documents
```bash
python ingest_sample_kb.py
```
The first run creates the Pinecone index (dimension 384, cosine) and downloads the MiniLM model (about 90 MB, cached afterwards). Re-running it is safe: chunk IDs are stable, so vectors are overwritten, not duplicated. IDs are based on the file name, so two different documents must not share a name.

### 5. Start the server
```bash
python run.py
```
- Chat UI: http://127.0.0.1:8000
- Interactive API docs: http://127.0.0.1:8000/docs

---

## 6. Running with Docker

The image contains Python, all dependencies and the pre-downloaded embedding model. Keys are passed in at runtime from `.env` and are **never** built into the image.

```bash
docker compose up --build        # first build takes a few minutes
```
Open http://localhost:8000.

| Command | What it does |
|---|---|
| `docker compose up --build -d` | Build and run in the background |
| `docker compose ps` | Container status and health |
| `docker compose logs -f app` | Follow the logs |
| `docker compose down` | Stop and remove the container (data is kept) |
| `docker compose down -v` | Also delete the volumes (erases audit history and uploads) |
| `docker compose run --rm app python ingest_sample_kb.py` | Run ingestion inside a container |

The SQLite database (`/app/storage/audit.db`) and uploaded documents live in **named volumes**, so they survive rebuilds.

View the latest audit rows from inside the container:
```bash
docker compose exec app python -c "import sqlite3; c=sqlite3.connect('/app/storage/audit.db'); [print(r) for r in c.execute('SELECT id, created_at, source_used, question FROM query_audit ORDER BY id DESC LIMIT 10')]"
```

---

## 7. Using the app

**Chat:** ask an HR question. Each answer shows:
- a **source badge**: 🟢 Company knowledge base · 🟠 External web search · ⚪ Direct reply · 🔴 Not enough evidence
- **citations**: company file names, or clickable web links
- **"How I got this answer"**: the agent's step-by-step trace

**Add a company document (admins):** in the sidebar, enter the admin key, choose a PDF, TXT, MD or DOCX file (max 10 MB) and click **Upload and index**. The document can be searched a few seconds later, with no code change or restart.

---

## 8. API reference

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | none | Server status, model name, which keys are configured |
| `POST` | `/api/chat` | none | Ask the agent a question |
| `POST` | `/api/ingest` | `X-Admin-Key` | Upload a document and index it in Pinecone |
| `GET` | `/api/audit?limit=20` | `X-Admin-Key` | Recent questions and usage statistics |

### `POST /api/chat`
Request:
```json
{ "question": "How many vacation days do I get after 6 years?" }
```
Response:
```json
{
  "answer": "After 6 years of service, full-time employees receive 27 days of paid vacation...",
  "source_used": "private_kb",
  "route": "kb",
  "trace": [
    "Router → KB",
    "Private KB retrieval → 4 chunks: ['leave_policy.md', 'remote_work_policy.md', ...]",
    "KB evidence grade → GOOD",
    "Answer generation → PRIVATE KB"
  ],
  "citations": [
    { "title": "leave_policy.md", "url": "", "type": "private_kb" }
  ]
}
```
`source_used` is one of `private_kb`, `web_search`, `direct`, `insufficient_evidence`.

### `POST /api/ingest`
```bash
curl -X POST http://127.0.0.1:8000/api/ingest \
  -H "X-Admin-Key: <your-admin-key>" \
  -F "file=@sabbatical_policy.md"
```
```json
{ "filename": "sabbatical_policy.md", "chunks": 1, "vectors": 1 }
```
On Windows PowerShell, use `curl.exe` instead of `curl`.

| Status | Meaning |
|---|---|
| `400` | Unsupported file type, empty file, or no readable text (for example a scanned PDF) |
| `401` | Missing or wrong admin key |
| `413` | File larger than 10 MB |
| `422` | Invalid request body (for example an empty question) |
| `503` | The agent failed (for example a Gemini outage or rate limit; details are in the server logs), or admin endpoints are disabled because `ADMIN_API_KEY` is not set |

---

## 9. Configuration

All settings live in `app/core/config.py` and can be overridden in `.env` (names are case-insensitive).

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Gemini API key (**required**) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model used by every LLM step |
| `PINECONE_API_KEY` | — | Pinecone key (**required**) |
| `PINECONE_INDEX_NAME` | `hr-policy-assistant` | Pinecone index |
| `PINECONE_NAMESPACE` | `company-hr-kb` | Namespace inside the index |
| `TAVILY_API_KEY` | — | Tavily key (**required** for web fallback) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `EMBEDDING_DIM` | `384` | Must match the embedding model and the Pinecone index |
| `TOP_K` | `4` | Chunks retrieved per search |
| `MAX_RETRIES` | `1` | Query rewrites allowed before giving up |
| `ADMIN_API_KEY` | — | Protects `/api/ingest` and `/api/audit`; both are disabled until it is set |
| `APP_NAME` | `Enterprise HR Policy Assistant` | Shown in the UI and API docs |

---

## 10. Demo scenarios

The LLM makes the decisions, so the exact path can vary between runs.

| Ask | Expected path | What it shows |
|---|---|---|
| "How many vacation days do I get after 6 years?" | Router → KB · KB GOOD · KB answer (27 days) | Applies a company rule; no web call |
| "Can I work remotely from Spain for a month?" | KB GOOD · KB answer (20 working days a year, request to HR 30 days before) | Company policy comes before general web advice |
| "I have a problem with my pay, what should I do?" | KB GOOD · payroll contact and 30-day deadline | Handles a vague question |
| "What is the current legal minimum wage in France?" | KB WEAK · web search · web GOOD | Chooses another source; the answer is labeled external |
| "What is the door code of the YYY Company Lyon office?" | KB WEAK · web WEAK · rewrite · still WEAK · insufficient | Refuses to invent an answer |
| "Hello!" | Router → DIRECT | No retrieval for small talk |
| Upload your own `sabbatical_policy.md`, then ask about sabbaticals | before: web or insufficient · after: KB GOOD | Live knowledge update, no restart |

---

## 11. Design decisions

- **LLM grader instead of a similarity threshold.** A vector database always returns results, even irrelevant ones, and similarity scores aren't reliable across questions. An LLM reads the chunks and judges whether they actually answer the question.
- **`question` vs `current_query`.** Searches use the (possibly rewritten) `current_query`. Grading and answering always use the user's original `question`.
- **Structured outputs** (`Literal["kb", "direct"]`, `Literal["good", "weak"]`) guarantee the router and graders return valid values.
- **One file per external choice.** `llm.py`, `websearch.py` and `audit.py` each hide one provider behind a small interface. Switching LLM providers means changing one file.
- **Stable chunk IDs** (hash of file name + page + start index) make re-ingestion idempotent.
- **No silent index deletion.** If the Pinecone index dimension doesn't match the embedding model, the app stops with a clear error.
- **The audit log never breaks the answer.** Logging errors are recorded, but the user still gets their response.
- **Security:**
  - web evidence is treated as untrusted data (prompt-injection rule in the prompt);
  - answers are rendered with `textContent` (no XSS), and only `http(s)` citation links are clickable;
  - upload filename sanitization (no path traversal), type check and 10 MB limit;
  - timing-safe admin key comparison (`secrets.compare_digest`);
  - the audit endpoint is admin-only, and admin endpoints are disabled when no key is set;
  - no secrets in the Docker image, and the container runs as a non-root user.
- **Blocking work in `def` endpoints** so FastAPI runs it in a thread pool and the server stays responsive.

### Privacy
HR questions can be sensitive (health, family, conflicts at work), so know where the data goes:
- questions and document excerpts are sent to **Google Gemini**;
- when the documents don't answer a question, the search query is sent to **Tavily**: first the employee's original wording, then, on a retry, a rewritten query that is told to leave out personal details;
- the text of indexed documents is stored in **Pinecone**;
- every question and answer is stored in full in the **local audit log**, with no automatic deletion.

The chat page warns users not to enter personal information. This is a learning project: before using it with real employees, add sign-in, PII masking and a retention period, and check your providers' data terms.

### Cost per question
| Path | LLM calls |
|---|---|
| Direct reply | 2 |
| Answer from KB | 3 |
| Answer from web | 4 |
| Worst case (rewrite, still insufficient) | 6 + 2 web searches |

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv; install with `python -m pip install ...` |
| `404 model not found` from Gemini | Choose a current model in Google AI Studio and update `GEMINI_MODEL` |
| `429` / `RESOURCE_EXHAUSTED` | Free-tier rate limit reached; wait and retry |
| Pinecone dimension error | The index was created with another embedding model; delete it in the Pinecone console or use a new `PINECONE_INDEX_NAME` |
| New upload not found right away | Pinecone needs a few seconds to make new vectors searchable |
| `401 Invalid or missing admin key` | Check `ADMIN_API_KEY` in `.env` and restart the server after editing it |
| `/api/chat` returns `503` | Read the server terminal: the full error is logged there |
| Docker: `port is already allocated` | Stop `python run.py` or change the port mapping |
| `GET /favicon.ico 404` in the logs | Harmless; the browser is asking for a tab icon |

---

## 13. Roadmap

- [ ] Evaluation set and script (expected routes, sources and facts) to measure every change
- [ ] Delete a document's old vectors before re-indexing; document list and delete endpoints
- [ ] Reranking and hybrid (vector + keyword) search
- [ ] Conversation memory for follow-up questions
- [ ] Streaming answers and live status messages
- [ ] User feedback (👍 / 👎) stored in the audit log
- [ ] "Contact HR" action with human confirmation
- [ ] User accounts with roles, rate limiting, PII masking
- [ ] Automated tests and CI; cloud deployment

---

## 14. License and credits
Licensed under the [Apache License 2.0](LICENSE).

This project reuses and modifies code from [entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot](https://github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot), also under Apache-2.0. See [NOTICE](NOTICE) for details.

YYY Company and all sample documents are fictional.
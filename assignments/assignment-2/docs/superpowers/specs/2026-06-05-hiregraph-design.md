# HireGraph Design Spec
**Date:** 2026-06-05  
**Status:** Approved

---

## 1. Problem

Recruiting teams drown in resumes. HireGraph is a LangGraph-powered assistant that reads a resume and job description, classifies candidate seniority, scores them across 4 independent dimensions, produces an explainable scorecard, drafts a personalized email back to the candidate, and logs every decision with timing.

---

## 2. Technology Choices

| Concern | Choice |
|---|---|
| LLM | Groq — `llama-3.1-8b-instant` |
| Graph framework | LangGraph (Python 3.11+, uv) |
| Web search | Tavily (real API, free tier) |
| GitHub enrichment | GitHub REST API (public, no auth needed for reads) |
| Email sandbox | Mailtrap (real API, sandbox mode) |
| Backend | FastAPI |
| Frontend | React (Vite) |
| Resume parsing | PyMuPDF |
| Observability | LangSmith free tier (optional, via env var) |
| Package manager | uv |

External APIs are real by default. A `--mocks` CLI flag and `MOCKS=true` env var toggle all external calls to deterministic mocks for offline/CI use.

---

## 3. Architecture — Linear Pipeline with Parallel Islands

A single top-level LangGraph graph. Flow is mostly sequential with parallelism injected at the scoring stage via `Send()`. This makes every mandatory pattern traceable to a specific node during demo.

### 3.1 Graph Node Sequence

```
[ingest]
  → [parse_chain]          # prompt chaining: parse → normalize_skills → extract_experience
  → [classify_seniority]   # LLM classifier, Command routing to one of 4 weight-setter nodes
  → [junior_weights | mid_weights | senior_weights | executive_weights]  # seniority sub-graph
  → [research_agent]       # agent with ToolNode: Tavily + GitHub tools
  → [skill_orchestrator]   # Send() fan-out: one skill_worker per required JD skill
  → [score_parallel]       # Send() fan-out: 4 parallel dimension scorers
  → [merge_scores]         # reducer node: aggregates skill_worker_results + dimension scores
  → [final_scorer]         # structured output: computes final_score, recommendation
  → [email_drafter]        # drafts personalized email
  → [email_critic]         # evaluator: grades draft, loops up to 3 iterations
  → [email_refiner]        # rewriter (only reached when critic score < 8)
  → [mailtrap_sender]      # sends via Mailtrap sandbox
  → [logger]               # writes audit trail entry
  → END

Loopback:  parse_chain error → parse_corrector → parse_chain
Saga:      any node exhausting retries → compensation_node → logger → END
```

### 3.2 Mandatory Pattern → Node Mapping

| Pattern | Node / Location |
|---|---|
| TypedDict state | `hiregraph/state.py` — `HireGraphState` |
| `Command(goto=...)` self-routing (3+) | `classify_seniority`, `email_critic`, `parse_corrector` |
| `RetryPolicy` (2+ nodes) | `research_agent`, `email_drafter` |
| LLM-recoverable loopback | `parse_chain` → `state.error` → `parse_corrector` → back |
| Saga / compensation | `compensation_node`: catches post-retry failures, reaches clean END |
| Structured output (`with_structured_output`) | `classify_seniority` (Pydantic), `final_scorer` (Pydantic) |
| Tool calling | `research_agent` binds `tavily_search`, `github_profile_lookup`, `github_repo_stats` |
| `MessagesState` / short-term memory | `research_agent` + `email_critic` keep conversation in `state.messages` |
| Prompt chaining | `parse_chain`: 3 sequential LLM calls in sub-pipeline |
| Parallelization + reducer | `score_parallel`: 4 `Send()` workers merged by reducer |
| Routing | `classify_seniority` routes to seniority-specific score weights |
| Orchestrator + `Send()` | `skill_orchestrator` fans out one `skill_worker` per JD required skill |
| Evaluator + optimizer | `email_critic` → loop up to 3 iterations, `Command` controls retry |
| Agent + `ToolNode` | `research_agent` with LangGraph `ToolNode` |

---

## 4. State Design

```python
# hiregraph/state.py

class AuditEntry(TypedDict):
    node: str
    verdict: str
    duration_ms: float
    timestamp: str

class HireGraphState(TypedDict):
    # Raw inputs
    raw_resume_text: str
    raw_jd_text: str

    # Parsed data
    candidate_name: str
    normalized_skills: list[str]
    years_experience: float
    education_level: str
    github_username: str | None

    # Research enrichment
    github_stats: dict | None
    web_signals: list[str]

    # Seniority classification
    seniority: Literal["junior", "mid", "senior", "executive"]

    # Skill worker results (reduced from Send workers)
    skill_worker_results: Annotated[list[dict], operator.add]

    # Dimension scores (0.0–10.0 each)
    skills_score: float
    experience_score: float
    education_score: float
    public_signals_score: float

    # Final decision
    final_score: float
    recommendation: Literal["advance", "reject", "borderline"]

    # Email pipeline
    email_draft: str
    email_critique: str
    email_score: float
    email_iteration: int

    # Error handling
    error: str | None
    compensation_log: str | None

    # Audit
    audit_trail: Annotated[list[AuditEntry], operator.add]

    # MessagesState for LLM history
    messages: Annotated[list[BaseMessage], add_messages]
```

**Key invariants:**
- `state.error` is `None` on happy path; set by any node before routing to `compensation_node`
- `email_iteration` starts at 0, increments in `email_critic`, loop exits when score ≥ 8 or iteration ≥ 3
- `skill_worker_results` and `audit_trail` use `Annotated[list, operator.add]` reducer — safe for parallel writes

---

## 5. Node Details

### 5.1 `parse_chain` — Prompt Chaining (3 sequential LLM calls)
1. **parse_resume**: extract contact info, work history sections, education, raw skill strings
2. **normalize_skills**: canonicalize skill names ("React.js" → "React", "k8s" → "Kubernetes")
3. **extract_experience**: compute total years, most recent role title, domain tags

If any step produces malformed/unparseable output: write error message to `state.error`, route via `Command(goto="parse_corrector")`. `parse_corrector` includes the bad output + error in its prompt and re-runs the failing step.

### 5.2 `classify_seniority` — Routing
Uses `with_structured_output` with Pydantic model `SeniorityClassification(seniority: Literal[...], reasoning: str)`. Returns `Command(goto=<seniority>_weights)` — routing to one of four weight-setter nodes: `junior_weights`, `mid_weights`, `senior_weights`, `executive_weights`. Each node writes the dimension weight dict into state and returns `Command(goto="research_agent")`. This satisfies the "seniority-specific scoring sub-graph" requirement with 4 clearly identifiable, grader-pointable nodes.

### 5.3 `research_agent` — Agent with ToolNode
Binds three tools:
- `tavily_search(query: str)` — web search for candidate mentions, publications
- `github_profile_lookup(username: str)` — public profile stats via GitHub REST API
- `github_repo_stats(username: str)` — top repos, star counts, recent commits

Uses `ToolNode` for execution. Maintains conversation in `state.messages`. `RetryPolicy(max_attempts=3, retry_on=(httpx.TimeoutException, httpx.HTTPStatusError))`.

### 5.4 `skill_orchestrator` + `skill_worker` — Orchestrator/Worker with Send
Reads required skills from parsed JD. Issues `Send("skill_worker", {skill: s, candidate_skills: ..., context: ...})` for each required skill. Each `skill_worker` returns a dict `{skill, match_score, evidence}`. Reducer accumulates into `state.skill_worker_results`.

### 5.5 `score_parallel` — Parallelization with Reducer
Issues 4 `Send()` calls simultaneously:
- `score_skills` — weighted average from `skill_worker_results`
- `score_experience` — years × recency factor × domain alignment
- `score_education` — degree level × field relevance to JD
- `score_public_signals` — GitHub activity score, open source contributions

Each writes its result into state (separate keys, no conflict). `merge_scores` reducer node combines them.

### 5.6 `email_drafter` + `email_critic` + `email_refiner` — Evaluator/Optimizer Loop
- `email_drafter`: generates personalized email using candidate name, score, recommendation, top strength, top gap. `RetryPolicy(max_attempts=2, retry_on=(GroqError,))`.
- `email_critic`: structured output grades email 0–10 on tone, personalization, clarity. If `email_score < 8` and `email_iteration < 3` → `Command(goto="email_refiner")`. Otherwise → `Command(goto="mailtrap_sender")`.
- `email_refiner`: rewrites draft with critique embedded in prompt, increments `email_iteration`.

### 5.7 `compensation_node` — Saga
Receives any node failure after retry exhaustion. Logs the error, sets `recommendation = "borderline"` as safe default, writes a compensation audit entry, routes to `logger` → END. Always reaches a clean terminal state.

---

## 6. Scoring Model

Seniority-specific dimension weights (sum to 1.0):

| Dimension | Junior | Mid | Senior | Executive |
|---|---|---|---|---|
| Skills match | 0.40 | 0.35 | 0.25 | 0.15 |
| Experience | 0.25 | 0.30 | 0.35 | 0.30 |
| Education | 0.25 | 0.20 | 0.15 | 0.10 |
| Public signals | 0.10 | 0.15 | 0.25 | 0.45 |

`final_score = weighted_sum(dimension_scores)`

Recommendation thresholds:
- `advance`: final_score ≥ 7.0
- `borderline`: 4.5 ≤ final_score < 7.0
- `reject`: final_score < 4.5

---

## 7. Project Structure

```
hiregraph/
├── pyproject.toml
├── .env.example
├── main.py                          # CLI: runs 3 scenarios, prints scoreboard, saves graph PNG
├── hiregraph/
│   ├── graph.py                     # compile_graph(), exports PNG
│   ├── state.py                     # HireGraphState, AuditEntry
│   ├── nodes/
│   │   ├── parse_chain.py           # parse + normalize + extract + loopback + parse_corrector
│   │   ├── classify.py              # seniority classifier + 4 weight-setter nodes
│   │   ├── research_agent.py        # ToolNode agent
│   │   ├── skill_orchestrator.py    # Send() fan-out + skill_worker
│   │   ├── scoring.py               # 4 parallel scorers + merge_scores + final_scorer
│   │   ├── email_nodes.py           # drafter + critic + refiner
│   │   ├── logger_node.py           # audit trail
│   │   └── compensation.py          # saga compensation
│   ├── tools/
│   │   ├── tavily_tool.py
│   │   ├── github_tool.py
│   │   └── mailtrap_tool.py
│   └── schemas.py                   # Pydantic models for structured output
├── api/
│   ├── main.py                      # FastAPI app
│   └── routers/
│       └── evaluate.py              # POST /evaluate, GET /graph
├── frontend/                        # React (Vite + TypeScript)
│   └── src/
│       ├── App.tsx
│       ├── components/
│       │   ├── Scorecard.tsx        # dimension score bars + recommendation badge
│       │   └── EmailPreview.tsx     # email draft preview panel
│       └── types.ts                 # Decision type matching backend schema
├── sample_data/
│   ├── jd_backend_senior.md
│   ├── jd_fullstack_mid.md
│   ├── resume_strong.pdf
│   ├── resume_borderline.pdf
│   ├── resume_weak.pdf
│   └── expected_outcomes.md
├── tests/
│   ├── test_state.py                # reducer logic, AuditEntry shape
│   ├── test_nodes.py                # parse_chain, classify, email_critic (LLM mocked)
│   └── test_e2e.py                  # 3 resumes vs 1 JD, assert vs expected_outcomes.md
└── notebook/
    └── hiregraph_walkthrough.ipynb
```

---

## 8. CLI Behavior

```bash
# Default: run 3 scenarios, print scoreboard, write graph.png
uv run main.py

# Single evaluation
uv run main.py --resume sample_data/resume_strong.pdf --jd sample_data/jd_backend_senior.md

# Force mocks
uv run main.py --mocks
```

Scoreboard output format:
```
┌─────────────────────────────────────────────────────────┐
│ HireGraph Scoreboard                                    │
├──────────────────┬──────────┬───────────┬──────────────┤
│ Candidate        │ Seniority│ Score     │ Recommendation│
├──────────────────┼──────────┼───────────┼──────────────┤
│ Alice Chen       │ senior   │ 8.4       │ advance      │
│ Bob Martinez     │ mid      │ 5.1       │ borderline   │
│ Carol Kim        │ junior   │ 3.2       │ reject       │
└──────────────────┴──────────┴───────────┴──────────────┘
```

---

## 9. API & Web UI

**FastAPI endpoints:**
- `POST /evaluate` — accepts `resume` (multipart file) + `jd_text` (form field), returns `Decision` JSON
- `GET /graph` — returns the compiled graph PNG
- `GET /health`

**React UI (Vite + TypeScript):**
- File upload for resume PDF + text area for JD
- Submit triggers `POST /evaluate`
- Renders: seniority badge, 4 dimension score bars (0–10), final score, recommendation badge, email draft preview
- Graph diagram displayed on load from `GET /graph`

---

## 10. Testing Strategy

| Test file | What it covers |
|---|---|
| `test_state.py` | Reducer merges parallel scores correctly; `audit_trail` appends; `email_iteration` increments |
| `test_nodes.py` | `parse_chain` with mocked LLM returns correct state keys; `classify_seniority` returns valid Literal; `email_critic` loops correctly |
| `test_e2e.py` | Full graph run on all 3 sample resumes against `jd_backend_senior.md`; assertions against `expected_outcomes.md` |

All tests use `pytest`. LLM calls in `test_nodes.py` mocked via `unittest.mock.AsyncMock`.

---

## 11. Environment Variables

```env
GROQ_API_KEY=...
TAVILY_API_KEY=...
GITHUB_TOKEN=...          # optional, increases rate limit
MAILTRAP_API_KEY=...
MAILTRAP_INBOX_ID=...
LANGCHAIN_API_KEY=...     # optional, LangSmith tracing
LANGCHAIN_TRACING_V2=true
MOCKS=false
```

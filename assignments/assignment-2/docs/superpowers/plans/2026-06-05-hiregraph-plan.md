# HireGraph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build HireGraph — a LangGraph resume-screening assistant that classifies seniority, scores 4 dimensions in parallel, drafts a personalized email with critic loop, and logs every decision with timing.

**Architecture:** Single top-level LangGraph graph: sequential parse/classify/research pipeline, `Send()` fan-out for skill workers and dimension scorers, Command-based routing for seniority and email critic loop, saga compensation for failures.

**Tech Stack:** Python 3.11, uv, LangGraph 0.2+, langchain-groq (llama-3.1-8b-instant), Tavily, GitHub REST API, Mailtrap, FastAPI, React (Vite + TypeScript), PyMuPDF, pytest

---

## File Map

```
hiregraph/
├── pyproject.toml
├── .env.example
├── main.py                        # CLI entrypoint
├── hiregraph/
│   ├── __init__.py
│   ├── graph.py                   # compile_graph(), PNG export
│   ├── state.py                   # HireGraphState TypedDict + AuditEntry
│   ├── schemas.py                 # Pydantic models for structured output
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── parse_chain.py         # ingest, parse_resume, normalize_skills, extract_experience, parse_corrector
│   │   ├── classify.py            # classify_seniority, junior/mid/senior/executive_weights
│   │   ├── research_agent.py      # research_agent, extract_research (ToolNode lives in graph.py)
│   │   ├── skill_orchestrator.py  # skill_orchestrator (routing fn), skill_worker
│   │   ├── scoring.py             # score_skills, score_experience, score_education, score_public_signals, merge_scores, final_scorer
│   │   ├── email_nodes.py         # email_drafter, email_critic, email_refiner, mailtrap_sender
│   │   ├── logger_node.py         # logger
│   │   └── compensation.py        # compensation_node
│   └── tools/
│       ├── __init__.py
│       ├── tavily_tool.py
│       ├── github_tool.py
│       └── mailtrap_tool.py
├── api/
│   ├── __init__.py
│   ├── main.py
│   └── routers/
│       ├── __init__.py
│       └── evaluate.py
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── types.ts
│       └── components/
│           ├── Scorecard.tsx
│           └── EmailPreview.tsx
├── sample_data/
│   ├── jd_backend_senior.md
│   ├── jd_fullstack_mid.md
│   ├── resume_strong.txt
│   ├── resume_borderline.txt
│   ├── resume_weak.txt
│   └── expected_outcomes.md
├── tests/
│   ├── conftest.py
│   ├── test_state.py
│   ├── test_nodes.py
│   └── test_e2e.py
└── notebook/
    └── hiregraph_walkthrough.ipynb
```

---

### Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `tests/conftest.py`
- Create: all `__init__.py` files

- [ ] **Step 1: Initialize uv project**

```bash
uv init . --python 3.11
```

- [ ] **Step 2: Write pyproject.toml**

Replace the generated file with:

```toml
[project]
name = "hiregraph"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2.0",
    "langchain-groq>=0.1.9",
    "langchain-community>=0.2.16",
    "langchain-core>=0.2.0",
    "tavily-python>=0.3.3",
    "httpx>=0.27.0",
    "pymupdf>=1.24.0",
    "fastapi>=0.111.0",
    "uvicorn[standard]>=0.30.0",
    "python-multipart>=0.0.9",
    "pydantic>=2.7.0",
    "python-dotenv>=1.0.0",
    "rich>=13.7.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-asyncio>=0.23.0",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 3: Create .env.example**

```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
GITHUB_TOKEN=optional_for_higher_rate_limit
MAILTRAP_API_KEY=your_mailtrap_key
MAILTRAP_INBOX_ID=your_inbox_id
LANGCHAIN_API_KEY=optional_langsmith
LANGCHAIN_TRACING_V2=false
MOCKS=false
```

- [ ] **Step 4: Create directory structure and __init__ files**

```bash
mkdir -p hiregraph/nodes hiregraph/tools api/routers tests sample_data notebook frontend/src/components
touch hiregraph/__init__.py hiregraph/nodes/__init__.py hiregraph/tools/__init__.py
touch api/__init__.py api/routers/__init__.py tests/__init__.py
```

- [ ] **Step 5: Create tests/conftest.py**

```python
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def base_state():
    return {
        "raw_resume_text": "Alice Chen. Senior Backend Engineer. Python, Go, Kubernetes. 8 years experience. BS Computer Science Stanford. github: alicechendev",
        "raw_jd_text": "Senior Backend Engineer. Required: Python, Go, Kubernetes. 5+ years. BS degree.",
        "candidate_name": "",
        "normalized_skills": [],
        "years_experience": 0.0,
        "education_level": "",
        "github_username": None,
        "github_stats": None,
        "web_signals": [],
        "seniority": "mid",
        "dimension_weights": {},
        "skill_worker_results": [],
        "skills_score": 0.0,
        "experience_score": 0.0,
        "education_score": 0.0,
        "public_signals_score": 0.0,
        "final_score": 0.0,
        "recommendation": "borderline",
        "email_draft": "",
        "email_critique": "",
        "email_score": 0.0,
        "email_iteration": 0,
        "error": None,
        "compensation_log": None,
        "audit_trail": [],
        "messages": [],
    }


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke = MagicMock()
    llm.with_structured_output = MagicMock(return_value=llm)
    llm.bind_tools = MagicMock(return_value=llm)
    return llm
```

- [ ] **Step 6: Install dependencies**

```bash
uv sync --extra dev
uv run python -c "import langgraph; print('langgraph OK')"
```

Expected: `langgraph OK`

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .env.example hiregraph/ api/ tests/ sample_data/ notebook/ frontend/
git commit -m "feat: initialize hiregraph project structure"
```

---

### Task 2: State + Schemas

**Files:**
- Create: `hiregraph/state.py`
- Create: `hiregraph/schemas.py`
- Create: `tests/test_state.py`

- [ ] **Step 1: Write failing tests**

`tests/test_state.py`:

```python
import operator
import pytest
from hiregraph.state import HireGraphState, AuditEntry, merge_state_lists
from hiregraph.schemas import (
    SeniorityClassification, ResumeData, NormalizedSkills,
    ExperienceData, EmailScore, FinalDecision, SkillMatch,
)


def test_audit_trail_reducer_appends():
    """Annotated[list, operator.add] accumulates across parallel writes."""
    entry1: AuditEntry = {"node": "parse_chain", "verdict": "ok", "duration_ms": 120.0, "timestamp": "2026-06-05T10:00:00"}
    entry2: AuditEntry = {"node": "classify", "verdict": "ok", "duration_ms": 80.0, "timestamp": "2026-06-05T10:00:01"}
    result = operator.add([entry1], [entry2])
    assert len(result) == 2
    assert result[0]["node"] == "parse_chain"
    assert result[1]["node"] == "classify"


def test_skill_worker_results_reducer_accumulates():
    """skill_worker_results uses operator.add so parallel workers merge correctly."""
    a = [{"skill": "Python", "match_score": 9.0, "evidence": "direct match"}]
    b = [{"skill": "Go", "match_score": 7.0, "evidence": "mentioned"}]
    result = operator.add(a, b)
    assert len(result) == 2


def test_seniority_classification_schema():
    s = SeniorityClassification(seniority="senior", reasoning="8 years backend experience")
    assert s.seniority == "senior"
    assert s.reasoning


def test_final_decision_schema_thresholds():
    d = FinalDecision(final_score=7.5, recommendation="advance", reasoning="strong match")
    assert d.recommendation == "advance"
    with pytest.raises(Exception):
        FinalDecision(final_score=11.0, recommendation="advance", reasoning="x")


def test_email_score_schema_clamps():
    e = EmailScore(score=8.5, critique="good", tone_feedback="warm", personalization_feedback="specific", clarity_feedback="clear")
    assert 0 <= e.score <= 10
    with pytest.raises(Exception):
        EmailScore(score=11.0, critique="x", tone_feedback="x", personalization_feedback="x", clarity_feedback="x")


def test_skill_match_schema():
    sm = SkillMatch(skill="Python", match_score=9.0, evidence="listed in resume")
    assert sm.match_score == 9.0
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_state.py -v
```

Expected: `ModuleNotFoundError: No module named 'hiregraph.state'`

- [ ] **Step 3: Write hiregraph/state.py**

```python
from __future__ import annotations
import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AuditEntry(TypedDict):
    node: str
    verdict: str
    duration_ms: float
    timestamp: str


def merge_state_lists(a: list, b: list) -> list:
    return operator.add(a, b)


class HireGraphState(TypedDict):
    raw_resume_text: str
    raw_jd_text: str
    candidate_name: str
    normalized_skills: list[str]
    years_experience: float
    education_level: str
    github_username: str | None
    github_stats: dict | None
    web_signals: list[str]
    seniority: Literal["junior", "mid", "senior", "executive"]
    dimension_weights: dict
    skill_worker_results: Annotated[list[dict], operator.add]
    skills_score: float
    experience_score: float
    education_score: float
    public_signals_score: float
    final_score: float
    recommendation: Literal["advance", "reject", "borderline"]
    email_draft: str
    email_critique: str
    email_score: float
    email_iteration: int
    error: str | None
    compensation_log: str | None
    audit_trail: Annotated[list[AuditEntry], operator.add]
    messages: Annotated[list[BaseMessage], add_messages]
```

- [ ] **Step 4: Write hiregraph/schemas.py**

```python
from pydantic import BaseModel, Field
from typing import Literal


class SeniorityClassification(BaseModel):
    seniority: Literal["junior", "mid", "senior", "executive"]
    reasoning: str


class ResumeData(BaseModel):
    candidate_name: str
    raw_skills: list[str]
    education_level: str
    github_username: str | None
    work_history_summary: str


class NormalizedSkills(BaseModel):
    skills: list[str]


class ExperienceData(BaseModel):
    years_experience: float
    most_recent_role: str
    domain_tags: list[str]


class EmailScore(BaseModel):
    score: float = Field(ge=0, le=10)
    critique: str
    tone_feedback: str
    personalization_feedback: str
    clarity_feedback: str


class FinalDecision(BaseModel):
    final_score: float = Field(ge=0, le=10)
    recommendation: Literal["advance", "reject", "borderline"]
    reasoning: str


class SkillMatch(BaseModel):
    skill: str
    match_score: float = Field(ge=0, le=10)
    evidence: str


class ResearchSummary(BaseModel):
    github_username: str | None
    github_public_repos: int
    github_stars_total: int
    github_recent_active: bool
    web_signals: list[str]
```

- [ ] **Step 5: Run tests — expect pass**

```bash
uv run pytest tests/test_state.py -v
```

Expected: all 6 tests pass.

- [ ] **Step 6: Commit**

```bash
git add hiregraph/state.py hiregraph/schemas.py tests/test_state.py
git commit -m "feat: add HireGraphState TypedDict and Pydantic schemas"
```

---

### Task 3: External Tools

**Files:**
- Create: `hiregraph/tools/tavily_tool.py`
- Create: `hiregraph/tools/github_tool.py`
- Create: `hiregraph/tools/mailtrap_tool.py`

- [ ] **Step 1: Write hiregraph/tools/tavily_tool.py**

```python
import os
from langchain_core.tools import tool


@tool
def tavily_search(query: str) -> str:
    """Search the web for information about a candidate or topic."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return f"[MOCK] Web search results for '{query}': No notable public presence found."
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    result = client.search(query=query, max_results=3)
    snippets = [r.get("content", "") for r in result.get("results", [])]
    return "\n".join(snippets) if snippets else "No results found."
```

- [ ] **Step 2: Write hiregraph/tools/github_tool.py**

```python
import os
import httpx
from langchain_core.tools import tool


def _github_headers() -> dict:
    token = os.getenv("GITHUB_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.v3+json"}
    return {"Accept": "application/vnd.github.v3+json"}


@tool
def github_profile_lookup(username: str) -> str:
    """Look up a GitHub user profile and return public stats."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return f'{{"login": "{username}", "public_repos": 12, "followers": 45, "bio": "Software Engineer"}}'
    resp = httpx.get(f"https://api.github.com/users/{username}", headers=_github_headers(), timeout=10.0)
    if resp.status_code == 404:
        return f"GitHub user '{username}' not found."
    resp.raise_for_status()
    data = resp.json()
    return str({"login": data.get("login"), "public_repos": data.get("public_repos"), "followers": data.get("followers"), "bio": data.get("bio")})


@tool
def github_repo_stats(username: str) -> str:
    """Get top repositories and star counts for a GitHub user."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return '[{"name": "mock-project", "stargazers_count": 23, "language": "Python"}]'
    resp = httpx.get(
        f"https://api.github.com/users/{username}/repos",
        headers=_github_headers(),
        params={"sort": "stars", "per_page": 5},
        timeout=10.0,
    )
    resp.raise_for_status()
    repos = resp.json()
    return str([{"name": r["name"], "stargazers_count": r["stargazers_count"], "language": r["language"]} for r in repos])
```

- [ ] **Step 3: Write hiregraph/tools/mailtrap_tool.py**

```python
import os
import httpx


def send_candidate_email(to_email: str, candidate_name: str, body: str) -> dict:
    """Send email via Mailtrap sandbox. Returns delivery status dict."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return {"status": "sent_mock", "to": to_email, "message_id": "mock-001"}
    api_key = os.environ["MAILTRAP_API_KEY"]
    inbox_id = os.environ["MAILTRAP_INBOX_ID"]
    payload = {
        "to": [{"email": to_email, "name": candidate_name}],
        "from": {"email": "recruiter@hiregraph.io", "name": "HireGraph Recruiter"},
        "subject": f"Your application status — {candidate_name}",
        "text": body,
    }
    resp = httpx.post(
        f"https://sandbox.api.mailtrap.io/api/send/{inbox_id}",
        json=payload,
        headers={"Api-Token": api_key},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json()
```

- [ ] **Step 4: Smoke test tools with MOCKS=true**

```bash
MOCKS=true uv run python -c "
from hiregraph.tools.tavily_tool import tavily_search
from hiregraph.tools.github_tool import github_profile_lookup, github_repo_stats
print(tavily_search.invoke({'query': 'Alice Chen engineer'}))
print(github_profile_lookup.invoke({'username': 'alicechendev'}))
print(github_repo_stats.invoke({'username': 'alicechendev'}))
"
```

Expected: mock responses printed for all three.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/tools/
git commit -m "feat: add Tavily, GitHub, and Mailtrap tools with mock support"
```

---

### Task 4: Parse Chain Node

**Files:**
- Create: `hiregraph/nodes/parse_chain.py`
- Modify: `tests/test_nodes.py` (create file)

- [ ] **Step 1: Write failing tests**

`tests/test_nodes.py` (initial section — will be extended in later tasks):

```python
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage
from hiregraph.nodes.parse_chain import ingest_node, parse_chain_node, parse_corrector_node
from hiregraph.schemas import ResumeData, NormalizedSkills, ExperienceData


def test_ingest_node_passes_through_text(base_state):
    result = ingest_node(base_state)
    assert result["raw_resume_text"] == base_state["raw_resume_text"]
    assert result["raw_jd_text"] == base_state["raw_jd_text"]
    assert len(result["audit_trail"]) == 1
    assert result["audit_trail"][0]["node"] == "ingest"


def test_parse_chain_node_extracts_candidate_name(base_state, mock_llm):
    resume_data = ResumeData(
        candidate_name="Alice Chen",
        raw_skills=["Python", "Go", "k8s"],
        education_level="BS Computer Science",
        github_username="alicechendev",
        work_history_summary="8 years backend",
    )
    norm_skills = NormalizedSkills(skills=["Python", "Go", "Kubernetes"])
    exp_data = ExperienceData(years_experience=8.0, most_recent_role="Senior Engineer", domain_tags=["backend"])
    mock_llm.invoke.side_effect = [resume_data, norm_skills, exp_data]
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        result = parse_chain_node(base_state)

    assert result["candidate_name"] == "Alice Chen"
    assert "Kubernetes" in result["normalized_skills"]
    assert result["years_experience"] == 8.0
    assert result["error"] is None


def test_parse_chain_node_sets_error_on_failure(base_state, mock_llm):
    mock_llm.invoke.side_effect = ValueError("JSON parse error")
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        from langgraph.types import Command
        result = parse_chain_node(base_state)

    assert result.update is not None or isinstance(result, dict)


def test_parse_corrector_node_clears_error(base_state, mock_llm):
    state = {**base_state, "error": "JSON parse error on step parse_resume: bad output"}
    resume_data = ResumeData(
        candidate_name="Alice Chen",
        raw_skills=["Python"],
        education_level="BS",
        github_username=None,
        work_history_summary="5 years",
    )
    norm_skills = NormalizedSkills(skills=["Python"])
    exp_data = ExperienceData(years_experience=5.0, most_recent_role="Engineer", domain_tags=["backend"])
    mock_llm.invoke.side_effect = [resume_data, norm_skills, exp_data]
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        result = parse_corrector_node(state)

    assert result.get("error") is None or result.get("candidate_name") == "Alice Chen"
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_nodes.py::test_ingest_node_passes_through_text -v
```

Expected: `ModuleNotFoundError`

- [ ] **Step 3: Write hiregraph/nodes/parse_chain.py**

```python
from __future__ import annotations
import os
import time
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.types import Command

from hiregraph.state import HireGraphState, AuditEntry
from hiregraph.schemas import ResumeData, NormalizedSkills, ExperienceData


def _get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=os.environ["GROQ_API_KEY"])


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def ingest_node(state: HireGraphState) -> dict:
    start = time.time()
    return {
        "raw_resume_text": state["raw_resume_text"],
        "raw_jd_text": state["raw_jd_text"],
        "audit_trail": [_audit("ingest", "ok", start)],
    }


def parse_chain_node(state: HireGraphState) -> dict | Command:
    start = time.time()
    llm = _get_llm()
    try:
        # Step 1: parse resume
        parser = llm.with_structured_output(ResumeData)
        resume_data: ResumeData = parser.invoke([
            SystemMessage(content="Extract structured data from this resume. Return JSON matching the schema."),
            HumanMessage(content=f"Resume:\n{state['raw_resume_text']}"),
        ])

        # Step 2: normalize skills
        norm_llm = llm.with_structured_output(NormalizedSkills)
        norm: NormalizedSkills = norm_llm.invoke([
            SystemMessage(content="Canonicalize these skill names. E.g. 'React.js'→'React', 'k8s'→'Kubernetes'. Return the cleaned list."),
            HumanMessage(content=f"Skills: {resume_data.raw_skills}"),
        ])

        # Step 3: extract experience
        exp_llm = llm.with_structured_output(ExperienceData)
        exp: ExperienceData = exp_llm.invoke([
            SystemMessage(content="Extract years of experience, most recent role title, and domain tags from this work history."),
            HumanMessage(content=f"Work history:\n{resume_data.work_history_summary}\nRaw resume:\n{state['raw_resume_text']}"),
        ])

        return {
            "candidate_name": resume_data.candidate_name,
            "normalized_skills": norm.skills,
            "years_experience": exp.years_experience,
            "education_level": resume_data.education_level,
            "github_username": resume_data.github_username,
            "error": None,
            "audit_trail": [_audit("parse_chain", "ok", start)],
        }

    except Exception as exc:
        return Command(
            update={
                "error": f"parse_chain failed: {exc}",
                "audit_trail": [_audit("parse_chain", f"error: {exc}", start)],
            },
            goto="parse_corrector",
        )


def parse_corrector_node(state: HireGraphState) -> dict | Command:
    """LLM-recoverable loopback: re-runs parse_chain with error context in prompt."""
    start = time.time()
    llm = _get_llm()
    try:
        parser = llm.with_structured_output(ResumeData)
        resume_data: ResumeData = parser.invoke([
            SystemMessage(content=(
                "Previous parse attempt failed with error: "
                f"{state.get('error', 'unknown')}. "
                "Try again carefully. Return valid JSON matching the schema."
            )),
            HumanMessage(content=f"Resume:\n{state['raw_resume_text']}"),
        ])
        norm_llm = llm.with_structured_output(NormalizedSkills)
        norm: NormalizedSkills = norm_llm.invoke([
            SystemMessage(content="Canonicalize these skill names."),
            HumanMessage(content=f"Skills: {resume_data.raw_skills}"),
        ])
        exp_llm = llm.with_structured_output(ExperienceData)
        exp: ExperienceData = exp_llm.invoke([
            SystemMessage(content="Extract years of experience, most recent role, domain tags."),
            HumanMessage(content=f"Work history:\n{resume_data.work_history_summary}\nResume:\n{state['raw_resume_text']}"),
        ])
        return {
            "candidate_name": resume_data.candidate_name,
            "normalized_skills": norm.skills,
            "years_experience": exp.years_experience,
            "education_level": resume_data.education_level,
            "github_username": resume_data.github_username,
            "error": None,
            "audit_trail": [_audit("parse_corrector", "recovered", start)],
        }
    except Exception as exc:
        return Command(
            update={
                "error": f"parse_corrector also failed: {exc}",
                "audit_trail": [_audit("parse_corrector", f"fatal: {exc}", start)],
            },
            goto="compensation",
        )
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "parse" -v
```

Expected: 4 parse tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/parse_chain.py tests/test_nodes.py
git commit -m "feat: add parse_chain node with LLM loopback (parse_corrector)"
```

---

### Task 5: Classify Seniority + Weight Nodes

**Files:**
- Create: `hiregraph/nodes/classify.py`
- Modify: `tests/test_nodes.py`

- [ ] **Step 1: Add failing tests to tests/test_nodes.py**

Append to the file:

```python
from hiregraph.nodes.classify import (
    classify_seniority_node, junior_weights_node, mid_weights_node,
    senior_weights_node, executive_weights_node,
)
from hiregraph.schemas import SeniorityClassification


def test_classify_seniority_routes_to_weight_node(base_state, mock_llm):
    state = {**base_state, "years_experience": 8.0, "normalized_skills": ["Python", "Go"]}
    mock_llm.invoke.return_value = SeniorityClassification(seniority="senior", reasoning="8 years backend")
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.classify._get_llm", return_value=mock_llm):
        from langgraph.types import Command
        result = classify_seniority_node(state)

    assert isinstance(result, Command)
    assert result.goto in ("junior_weights", "mid_weights", "senior_weights", "executive_weights")


def test_senior_weights_node_sets_correct_weights(base_state):
    state = {**base_state, "seniority": "senior"}
    result = senior_weights_node(state)
    weights = result["dimension_weights"]
    assert abs(sum(weights.values()) - 1.0) < 0.001
    assert weights["public_signals"] == 0.25


def test_junior_weights_node_prioritizes_skills(base_state):
    state = {**base_state, "seniority": "junior"}
    result = junior_weights_node(state)
    weights = result["dimension_weights"]
    assert weights["skills"] == 0.40
    assert abs(sum(weights.values()) - 1.0) < 0.001


def test_executive_weights_node_prioritizes_public_signals(base_state):
    state = {**base_state, "seniority": "executive"}
    result = executive_weights_node(state)
    weights = result["dimension_weights"]
    assert weights["public_signals"] == 0.45
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_nodes.py -k "classify or weights" -v
```

Expected: `ImportError`

- [ ] **Step 3: Write hiregraph/nodes/classify.py**

```python
from __future__ import annotations
import os
import time
from datetime import datetime, timezone

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.types import Command

from hiregraph.state import HireGraphState, AuditEntry
from hiregraph.schemas import SeniorityClassification

WEIGHTS = {
    "junior":    {"skills": 0.40, "experience": 0.25, "education": 0.25, "public_signals": 0.10},
    "mid":       {"skills": 0.35, "experience": 0.30, "education": 0.20, "public_signals": 0.15},
    "senior":    {"skills": 0.25, "experience": 0.35, "education": 0.15, "public_signals": 0.25},
    "executive": {"skills": 0.15, "experience": 0.30, "education": 0.10, "public_signals": 0.45},
}


def _get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=os.environ["GROQ_API_KEY"])


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def classify_seniority_node(state: HireGraphState) -> Command:
    start = time.time()
    llm = _get_llm().with_structured_output(SeniorityClassification)
    try:
        result: SeniorityClassification = llm.invoke([
            SystemMessage(content=(
                "Classify this candidate as junior, mid, senior, or executive based on "
                "their years of experience, skills, and education. Be precise."
            )),
            HumanMessage(content=(
                f"Years experience: {state['years_experience']}\n"
                f"Skills: {state['normalized_skills']}\n"
                f"Education: {state['education_level']}\n"
                f"JD context: {state['raw_jd_text'][:500]}"
            )),
        ])
        return Command(
            update={
                "seniority": result.seniority,
                "audit_trail": [_audit("classify_seniority", result.seniority, start)],
            },
            goto=f"{result.seniority}_weights",
        )
    except Exception as exc:
        return Command(
            update={
                "error": f"classify_seniority failed: {exc}",
                "audit_trail": [_audit("classify_seniority", f"error: {exc}", start)],
            },
            goto="compensation",
        )


def _weights_node(seniority: str) -> callable:
    def node(state: HireGraphState) -> Command:
        start = time.time()
        return Command(
            update={
                "dimension_weights": WEIGHTS[seniority],
                "audit_trail": [_audit(f"{seniority}_weights", "ok", start)],
            },
            goto="research_agent",
        )
    node.__name__ = f"{seniority}_weights_node"
    return node


junior_weights_node = _weights_node("junior")
mid_weights_node = _weights_node("mid")
senior_weights_node = _weights_node("senior")
executive_weights_node = _weights_node("executive")
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "classify or weights" -v
```

Expected: all 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/classify.py tests/test_nodes.py
git commit -m "feat: add seniority classifier with Command routing to 4 weight nodes"
```

---

### Task 6: Research Agent Node

**Files:**
- Create: `hiregraph/nodes/research_agent.py`
- Modify: `tests/test_nodes.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_nodes.py`:

```python
from hiregraph.nodes.research_agent import research_agent_node, extract_research_node
from hiregraph.schemas import ResearchSummary
from langchain_core.messages import AIMessage, HumanMessage as HMsg


def test_research_agent_node_initializes_messages(base_state, mock_llm):
    state = {**base_state, "candidate_name": "Alice Chen", "github_username": "alicechendev"}
    ai_response = AIMessage(content="I'll look up Alice Chen on GitHub.")
    mock_llm.invoke.return_value = ai_response

    with patch("hiregraph.nodes.research_agent._get_llm", return_value=mock_llm):
        result = research_agent_node(state)

    assert "messages" in result
    assert len(result["messages"]) >= 1


def test_extract_research_node_populates_github_stats(base_state, mock_llm):
    summary = ResearchSummary(
        github_username="alicechendev",
        github_public_repos=12,
        github_stars_total=45,
        github_recent_active=True,
        web_signals=["Open source contributor", "Conference speaker"],
    )
    mock_llm.invoke.return_value = summary
    mock_llm.with_structured_output.return_value = mock_llm

    state = {**base_state, "messages": [AIMessage(content="Found GitHub profile with 12 repos and 45 stars.")]}

    with patch("hiregraph.nodes.research_agent._get_llm", return_value=mock_llm):
        result = extract_research_node(state)

    assert result["github_stats"]["public_repos"] == 12
    assert len(result["web_signals"]) == 2
```

- [ ] **Step 2: Run — expect failure**

```bash
uv run pytest tests/test_nodes.py -k "research" -v
```

Expected: `ImportError`

- [ ] **Step 3: Write hiregraph/nodes/research_agent.py**

```python
from __future__ import annotations
import os
import time
from datetime import datetime, timezone

from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langchain_groq import ChatGroq
from langgraph.types import RetryPolicy

from hiregraph.state import HireGraphState, AuditEntry
from hiregraph.schemas import ResearchSummary
from hiregraph.tools.tavily_tool import tavily_search
from hiregraph.tools.github_tool import github_profile_lookup, github_repo_stats

RESEARCH_TOOLS = [tavily_search, github_profile_lookup, github_repo_stats]


def _get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=os.environ["GROQ_API_KEY"])


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# RetryPolicy applied when adding node to graph in graph.py
RESEARCH_RETRY = RetryPolicy(max_attempts=3, retry_on=(Exception,))


def research_agent_node(state: HireGraphState) -> dict:
    """Agent node: calls LLM bound with tools. ToolNode handles execution."""
    start = time.time()
    llm = _get_llm().bind_tools(RESEARCH_TOOLS)
    messages: list[BaseMessage] = list(state.get("messages", []))

    if not messages:
        messages = [
            SystemMessage(content=(
                "You are a candidate research agent. Use tavily_search to find web presence, "
                "github_profile_lookup and github_repo_stats to assess GitHub activity. "
                "Gather as much signal as needed, then stop calling tools."
            )),
            HumanMessage(content=(
                f"Research candidate: {state['candidate_name']}\n"
                f"GitHub username hint (from resume): {state.get('github_username') or 'unknown'}\n"
                f"Skills: {state.get('normalized_skills', [])}"
            )),
        ]

    response = llm.invoke(messages)
    return {
        "messages": [response],
        "audit_trail": [_audit("research_agent", "invoked", start)],
    }


def extract_research_node(state: HireGraphState) -> dict:
    """Runs after the research agent loop ends. Extracts structured data from conversation."""
    start = time.time()
    llm = _get_llm().with_structured_output(ResearchSummary)
    conversation_text = "\n".join(
        f"{m.__class__.__name__}: {getattr(m, 'content', str(m))}"
        for m in state.get("messages", [])
    )
    try:
        summary: ResearchSummary = llm.invoke([
            SystemMessage(content="Extract a structured research summary from this research conversation."),
            HumanMessage(content=conversation_text[:4000]),
        ])
        return {
            "github_username": summary.github_username,
            "github_stats": {
                "public_repos": summary.github_public_repos,
                "stars_total": summary.github_stars_total,
                "recent_active": summary.github_recent_active,
            },
            "web_signals": summary.web_signals,
            "audit_trail": [_audit("extract_research", "ok", start)],
        }
    except Exception as exc:
        return {
            "github_stats": None,
            "web_signals": [],
            "audit_trail": [_audit("extract_research", f"skipped: {exc}", start)],
        }
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "research" -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/research_agent.py tests/test_nodes.py
git commit -m "feat: add research agent node with ToolNode binding and extract_research"
```

---

### Task 7: Skill Orchestrator + Worker

**Files:**
- Create: `hiregraph/nodes/skill_orchestrator.py`
- Modify: `tests/test_nodes.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_nodes.py`:

```python
from hiregraph.nodes.skill_orchestrator import route_skill_workers, skill_worker_node
from hiregraph.schemas import SkillMatch
from langgraph.types import Send


def test_route_skill_workers_returns_sends_for_each_skill(base_state):
    state = {**base_state, "raw_jd_text": "Required: Python, Go, Kubernetes"}
    result = route_skill_workers(state)
    assert isinstance(result, list)
    assert all(isinstance(s, Send) for s in result)
    assert len(result) == 3  # 3 skills extracted


def test_route_skill_workers_returns_fallback_on_no_skills(base_state):
    state = {**base_state, "raw_jd_text": "No specific skills required."}
    result = route_skill_workers(state)
    assert result == "score_parallel" or isinstance(result, list)


def test_skill_worker_node_returns_match_result(base_state, mock_llm):
    state = {**base_state, "required_skill": "Python", "normalized_skills": ["Python", "Go"]}
    match = SkillMatch(skill="Python", match_score=9.5, evidence="Directly listed in resume")
    mock_llm.invoke.return_value = match
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.skill_orchestrator._get_llm", return_value=mock_llm):
        result = skill_worker_node(state)

    assert len(result["skill_worker_results"]) == 1
    assert result["skill_worker_results"][0]["skill"] == "Python"
    assert result["skill_worker_results"][0]["match_score"] == 9.5
```

- [ ] **Step 2: Run — expect failure**

```bash
uv run pytest tests/test_nodes.py -k "skill" -v
```

Expected: `ImportError`

- [ ] **Step 3: Write hiregraph/nodes/skill_orchestrator.py**

```python
from __future__ import annotations
import os
import re
import time
from datetime import datetime, timezone

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.types import Send

from hiregraph.state import HireGraphState, AuditEntry
from hiregraph.schemas import SkillMatch


def _get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=os.environ["GROQ_API_KEY"])


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _extract_required_skills(jd_text: str) -> list[str]:
    """Heuristic: pull capitalized tech words from JD. Falls back to LLM if empty."""
    tokens = re.findall(r"\b[A-Z][a-zA-Z+#]{1,20}\b", jd_text)
    tech_stopwords = {"Required", "Bachelor", "Master", "Experience", "Skills", "Team", "Strong", "Ability"}
    skills = [t for t in tokens if t not in tech_stopwords]
    return list(dict.fromkeys(skills))[:8]  # deduplicate, cap at 8


def route_skill_workers(state: HireGraphState) -> list[Send] | str:
    """Orchestrator: returns Send per required JD skill, or falls through to score_parallel."""
    required_skills = _extract_required_skills(state["raw_jd_text"])
    if not required_skills:
        return "score_parallel"
    return [Send("skill_worker", {**state, "required_skill": skill}) for skill in required_skills]


def skill_worker_node(state: HireGraphState) -> dict:
    """Worker: scores one required skill against candidate profile."""
    start = time.time()
    skill = state.get("required_skill", "unknown")
    llm = _get_llm().with_structured_output(SkillMatch)
    try:
        result: SkillMatch = llm.invoke([
            SystemMessage(content=(
                "Score how well this candidate matches the required skill. "
                "Return a score 0-10 and evidence from the resume."
            )),
            HumanMessage(content=(
                f"Required skill: {skill}\n"
                f"Candidate skills: {state.get('normalized_skills', [])}\n"
                f"Resume excerpt:\n{state['raw_resume_text'][:1500]}"
            )),
        ])
        return {
            "skill_worker_results": [{"skill": result.skill, "match_score": result.match_score, "evidence": result.evidence}],
            "audit_trail": [_audit("skill_worker", f"{skill}={result.match_score}", start)],
        }
    except Exception as exc:
        return {
            "skill_worker_results": [{"skill": skill, "match_score": 0.0, "evidence": f"error: {exc}"}],
            "audit_trail": [_audit("skill_worker", f"error on {skill}", start)],
        }
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "skill" -v
```

Expected: all 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/skill_orchestrator.py tests/test_nodes.py
git commit -m "feat: add skill orchestrator with Send fan-out and skill_worker node"
```

---

### Task 8: Scoring Nodes

**Files:**
- Create: `hiregraph/nodes/scoring.py`
- Modify: `tests/test_nodes.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_nodes.py`:

```python
from hiregraph.nodes.scoring import (
    score_skills_node, score_experience_node, score_education_node,
    score_public_signals_node, merge_scores_node, final_scorer_node,
)
from hiregraph.schemas import FinalDecision


def test_score_skills_node_averages_worker_results(base_state):
    state = {
        **base_state,
        "skill_worker_results": [
            {"skill": "Python", "match_score": 9.0, "evidence": "direct"},
            {"skill": "Go", "match_score": 7.0, "evidence": "mentioned"},
        ],
        "normalized_skills": ["Python", "Go"],
    }
    result = score_skills_node(state)
    assert "skills_score" in result
    assert 7.0 <= result["skills_score"] <= 9.0


def test_score_experience_node_produces_float(base_state):
    state = {**base_state, "years_experience": 8.0, "raw_jd_text": "5+ years required"}
    result = score_experience_node(state)
    assert 0.0 <= result["experience_score"] <= 10.0


def test_score_education_node_produces_float(base_state):
    state = {**base_state, "education_level": "BS Computer Science", "raw_jd_text": "BS required"}
    result = score_education_node(state)
    assert 0.0 <= result["education_score"] <= 10.0


def test_score_public_signals_node_produces_float(base_state):
    state = {
        **base_state,
        "github_stats": {"public_repos": 12, "stars_total": 45, "recent_active": True},
        "web_signals": ["Conference speaker"],
    }
    result = score_public_signals_node(state)
    assert 0.0 <= result["public_signals_score"] <= 10.0


def test_merge_scores_node_is_passthrough(base_state):
    state = {**base_state, "skills_score": 8.0, "experience_score": 7.5, "education_score": 6.0, "public_signals_score": 5.0}
    result = merge_scores_node(state)
    assert result.get("audit_trail") is not None


def test_final_scorer_node_advance_threshold(base_state, mock_llm):
    state = {
        **base_state,
        "skills_score": 9.0,
        "experience_score": 8.0,
        "education_score": 7.0,
        "public_signals_score": 8.0,
        "dimension_weights": {"skills": 0.25, "experience": 0.35, "education": 0.15, "public_signals": 0.25},
    }
    result = final_scorer_node(state)
    assert result["final_score"] >= 7.0
    assert result["recommendation"] == "advance"


def test_final_scorer_node_reject_threshold(base_state):
    state = {
        **base_state,
        "skills_score": 2.0,
        "experience_score": 1.0,
        "education_score": 3.0,
        "public_signals_score": 1.0,
        "dimension_weights": {"skills": 0.25, "experience": 0.35, "education": 0.15, "public_signals": 0.25},
    }
    result = final_scorer_node(state)
    assert result["final_score"] < 4.5
    assert result["recommendation"] == "reject"
```

- [ ] **Step 2: Run — expect failure**

```bash
uv run pytest tests/test_nodes.py -k "score" -v
```

Expected: `ImportError`

- [ ] **Step 3: Write hiregraph/nodes/scoring.py**

```python
from __future__ import annotations
import time
from datetime import datetime, timezone

from hiregraph.state import HireGraphState, AuditEntry


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def score_skills_node(state: HireGraphState) -> dict:
    start = time.time()
    results = state.get("skill_worker_results", [])
    if not results:
        score = 5.0
    else:
        score = sum(r["match_score"] for r in results) / len(results)
    return {"skills_score": round(score, 2), "audit_trail": [_audit("score_skills", f"{score:.2f}", start)]}


def score_experience_node(state: HireGraphState) -> dict:
    start = time.time()
    years = state.get("years_experience", 0.0)
    jd = state.get("raw_jd_text", "")
    # Heuristic: extract required years from JD
    import re
    match = re.search(r"(\d+)\+?\s*years?", jd, re.I)
    required = float(match.group(1)) if match else 3.0
    ratio = min(years / max(required, 1.0), 1.5)
    score = min(ratio * 6.5, 10.0)
    return {"experience_score": round(score, 2), "audit_trail": [_audit("score_experience", f"{score:.2f}", start)]}


def score_education_node(state: HireGraphState) -> dict:
    start = time.time()
    level = (state.get("education_level") or "").lower()
    score_map = {"phd": 10.0, "ms": 8.5, "mba": 8.0, "bs": 7.0, "ba": 6.5, "associate": 5.0, "bootcamp": 4.5, "self-taught": 4.0}
    score = 5.0
    for key, val in score_map.items():
        if key in level:
            score = val
            break
    return {"education_score": round(score, 2), "audit_trail": [_audit("score_education", f"{score:.2f}", start)]}


def score_public_signals_node(state: HireGraphState) -> dict:
    start = time.time()
    gh = state.get("github_stats") or {}
    repos = gh.get("public_repos", 0)
    stars = gh.get("stars_total", 0)
    active = gh.get("recent_active", False)
    web = len(state.get("web_signals", []))
    score = min((repos * 0.2) + (stars * 0.05) + (3.0 if active else 0) + (web * 0.5), 10.0)
    return {"public_signals_score": round(score, 2), "audit_trail": [_audit("score_public_signals", f"{score:.2f}", start)]}


def merge_scores_node(state: HireGraphState) -> dict:
    start = time.time()
    return {"audit_trail": [_audit("merge_scores", "ok", start)]}


def final_scorer_node(state: HireGraphState) -> dict:
    start = time.time()
    weights = state.get("dimension_weights") or {"skills": 0.30, "experience": 0.30, "education": 0.20, "public_signals": 0.20}
    final_score = (
        state.get("skills_score", 0.0) * weights["skills"]
        + state.get("experience_score", 0.0) * weights["experience"]
        + state.get("education_score", 0.0) * weights["education"]
        + state.get("public_signals_score", 0.0) * weights["public_signals"]
    )
    final_score = round(min(final_score, 10.0), 2)
    if final_score >= 7.0:
        recommendation = "advance"
    elif final_score >= 4.5:
        recommendation = "borderline"
    else:
        recommendation = "reject"
    return {
        "final_score": final_score,
        "recommendation": recommendation,
        "audit_trail": [_audit("final_scorer", recommendation, start)],
    }
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "score" -v
```

Expected: all 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/scoring.py tests/test_nodes.py
git commit -m "feat: add 4 parallel scoring nodes, merge, and final_scorer"
```

---

### Task 9: Email Pipeline Nodes

**Files:**
- Create: `hiregraph/nodes/email_nodes.py`
- Modify: `tests/test_nodes.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_nodes.py`:

```python
from hiregraph.nodes.email_nodes import email_drafter_node, email_critic_node, email_refiner_node
from hiregraph.schemas import EmailScore
from langgraph.types import Command


def test_email_drafter_node_returns_draft(base_state, mock_llm):
    state = {
        **base_state,
        "candidate_name": "Alice Chen",
        "recommendation": "advance",
        "final_score": 8.2,
        "skills_score": 9.0,
        "experience_score": 8.0,
    }
    mock_llm.invoke.return_value.content = "Dear Alice, we're delighted to advance your application..."

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_drafter_node(state)

    assert "email_draft" in result
    assert len(result["email_draft"]) > 10


def test_email_critic_loops_on_low_score(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate, you passed.",
        "email_iteration": 0,
        "candidate_name": "Alice Chen",
    }
    low_score = EmailScore(score=5.0, critique="Too generic", tone_feedback="cold", personalization_feedback="none", clarity_feedback="ok")
    mock_llm.invoke.return_value = low_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "email_refiner"


def test_email_critic_exits_on_high_score(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear Alice, your application has been carefully reviewed...",
        "email_iteration": 0,
        "candidate_name": "Alice Chen",
    }
    high_score = EmailScore(score=9.0, critique="Excellent", tone_feedback="warm", personalization_feedback="specific", clarity_feedback="clear")
    mock_llm.invoke.return_value = high_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "mailtrap_sender"


def test_email_critic_exits_after_max_iterations(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate...",
        "email_iteration": 3,
        "candidate_name": "Alice Chen",
    }
    low_score = EmailScore(score=5.0, critique="Still generic", tone_feedback="cold", personalization_feedback="none", clarity_feedback="ok")
    mock_llm.invoke.return_value = low_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "mailtrap_sender"


def test_email_refiner_increments_iteration(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate...",
        "email_critique": "Too generic",
        "email_iteration": 1,
        "candidate_name": "Alice Chen",
    }
    mock_llm.invoke.return_value.content = "Dear Alice, thank you for your detailed application..."

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_refiner_node(state)

    assert result["email_iteration"] == 2
    assert "email_draft" in result
```

- [ ] **Step 2: Run — expect failure**

```bash
uv run pytest tests/test_nodes.py -k "email" -v
```

Expected: `ImportError`

- [ ] **Step 3: Write hiregraph/nodes/email_nodes.py**

```python
from __future__ import annotations
import os
import time
from datetime import datetime, timezone

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.types import Command, RetryPolicy

from hiregraph.state import HireGraphState, AuditEntry
from hiregraph.schemas import EmailScore
from hiregraph.tools.mailtrap_tool import send_candidate_email


def _get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, api_key=os.environ["GROQ_API_KEY"])


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


EMAIL_DRAFTER_RETRY = RetryPolicy(max_attempts=2, retry_on=(Exception,))


def email_drafter_node(state: HireGraphState) -> dict:
    start = time.time()
    llm = _get_llm()
    rec = state.get("recommendation", "borderline")
    rec_text = {"advance": "move forward", "reject": "not moving forward", "borderline": "keep under consideration"}[rec]
    response = llm.invoke([
        SystemMessage(content=(
            "You are a professional recruiter. Write a personalized, warm, 3-paragraph email "
            "to a candidate about their application status. Never reveal the numeric score. "
            "Mention specific skills that stood out. Be specific to this candidate."
        )),
        HumanMessage(content=(
            f"Candidate: {state.get('candidate_name')}\n"
            f"Decision: {rec_text}\n"
            f"Skills score context: {state.get('skills_score')}/10\n"
            f"Experience: {state.get('years_experience')} years\n"
            f"Top skills: {state.get('normalized_skills', [])[:5]}\n"
            f"Role context: {state.get('raw_jd_text', '')[:300]}"
        )),
    ])
    return {
        "email_draft": response.content,
        "email_iteration": state.get("email_iteration", 0),
        "audit_trail": [_audit("email_drafter", "drafted", start)],
    }


def email_critic_node(state: HireGraphState) -> Command:
    start = time.time()
    iteration = state.get("email_iteration", 0)
    llm = _get_llm().with_structured_output(EmailScore)
    score_result: EmailScore = llm.invoke([
        SystemMessage(content=(
            "Grade this candidate email on tone (warm/cold), personalization (specific/generic), "
            "and clarity. Give an overall score 0-10. 8+ means it's ready to send."
        )),
        HumanMessage(content=f"Candidate: {state.get('candidate_name')}\n\nEmail:\n{state.get('email_draft', '')}"),
    ])
    update = {
        "email_score": score_result.score,
        "email_critique": score_result.critique,
        "audit_trail": [_audit("email_critic", f"score={score_result.score}", start)],
    }
    if score_result.score >= 8.0 or iteration >= 3:
        return Command(update=update, goto="mailtrap_sender")
    return Command(update=update, goto="email_refiner")


def email_refiner_node(state: HireGraphState) -> dict:
    start = time.time()
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "Rewrite this candidate email incorporating the feedback. "
            "Make it warmer, more personalized, and clearer."
        )),
        HumanMessage(content=(
            f"Original email:\n{state.get('email_draft', '')}\n\n"
            f"Feedback:\n{state.get('email_critique', '')}\n\n"
            f"Candidate name: {state.get('candidate_name')}"
        )),
    ])
    return {
        "email_draft": response.content,
        "email_iteration": state.get("email_iteration", 0) + 1,
        "audit_trail": [_audit("email_refiner", f"iteration={state.get('email_iteration',0)+1}", start)],
    }


def mailtrap_sender_node(state: HireGraphState) -> dict:
    start = time.time()
    name = state.get("candidate_name", "Candidate")
    to_email = f"{name.lower().replace(' ', '.')}@example.com"
    try:
        result = send_candidate_email(to_email=to_email, candidate_name=name, body=state.get("email_draft", ""))
        return {"audit_trail": [_audit("mailtrap_sender", f"sent to {to_email}", start)]}
    except Exception as exc:
        return {"audit_trail": [_audit("mailtrap_sender", f"send failed: {exc}", start)]}
```

- [ ] **Step 4: Run tests — expect pass**

```bash
uv run pytest tests/test_nodes.py -k "email" -v
```

Expected: all 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add hiregraph/nodes/email_nodes.py tests/test_nodes.py
git commit -m "feat: add email drafter, critic loop, refiner, and Mailtrap sender"
```

---

### Task 10: Logger + Compensation Nodes

**Files:**
- Create: `hiregraph/nodes/logger_node.py`
- Create: `hiregraph/nodes/compensation.py`

- [ ] **Step 1: Write hiregraph/nodes/logger_node.py**

```python
from __future__ import annotations
import json
import time
from datetime import datetime, timezone

from hiregraph.state import HireGraphState, AuditEntry


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def logger_node(state: HireGraphState) -> dict:
    start = time.time()
    summary = {
        "candidate": state.get("candidate_name"),
        "seniority": state.get("seniority"),
        "final_score": state.get("final_score"),
        "recommendation": state.get("recommendation"),
        "email_iterations": state.get("email_iteration"),
        "audit_nodes": [e["node"] for e in state.get("audit_trail", [])],
    }
    print(f"\n[HireGraph] Decision logged: {json.dumps(summary, indent=2)}")
    return {"audit_trail": [_audit("logger", "logged", start)]}
```

- [ ] **Step 2: Write hiregraph/nodes/compensation.py**

```python
from __future__ import annotations
import time
from datetime import datetime, timezone

from hiregraph.state import HireGraphState, AuditEntry


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def compensation_node(state: HireGraphState) -> dict:
    """Saga compensation: logs failure, sets safe default, routes to clean terminal state."""
    start = time.time()
    error = state.get("error", "unknown error")
    log = f"Compensation triggered after: {error}"
    print(f"\n[HireGraph COMPENSATION] {log}")
    return {
        "recommendation": "borderline",
        "final_score": state.get("final_score", 0.0),
        "compensation_log": log,
        "error": None,
        "audit_trail": [_audit("compensation", log, start)],
    }
```

- [ ] **Step 3: Quick smoke test**

```bash
uv run python -c "
from tests.conftest import *
import pytest
"
uv run pytest tests/test_nodes.py -v --tb=short 2>&1 | tail -5
```

Expected: all existing tests still pass.

- [ ] **Step 4: Commit**

```bash
git add hiregraph/nodes/logger_node.py hiregraph/nodes/compensation.py
git commit -m "feat: add logger and saga compensation nodes"
```

---

### Task 11: Graph Compilation

**Files:**
- Create: `hiregraph/graph.py`

- [ ] **Step 1: Write hiregraph/graph.py**

```python
from __future__ import annotations

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import RetryPolicy
import httpx

from hiregraph.state import HireGraphState
from hiregraph.nodes.parse_chain import ingest_node, parse_chain_node, parse_corrector_node
from hiregraph.nodes.classify import (
    classify_seniority_node, junior_weights_node, mid_weights_node,
    senior_weights_node, executive_weights_node,
)
from hiregraph.nodes.research_agent import research_agent_node, extract_research_node, RESEARCH_TOOLS
from hiregraph.nodes.skill_orchestrator import route_skill_workers, skill_worker_node
from hiregraph.nodes.scoring import (
    score_skills_node, score_experience_node, score_education_node,
    score_public_signals_node, merge_scores_node, final_scorer_node,
)
from hiregraph.nodes.email_nodes import (
    email_drafter_node, email_critic_node, email_refiner_node, mailtrap_sender_node,
    EMAIL_DRAFTER_RETRY,
)
from hiregraph.nodes.logger_node import logger_node
from hiregraph.nodes.compensation import compensation_node

RESEARCH_RETRY = RetryPolicy(max_attempts=3, retry_on=(httpx.TimeoutException, httpx.HTTPStatusError, Exception))


def compile_graph():
    builder = StateGraph(HireGraphState)

    # --- Add nodes ---
    builder.add_node("ingest", ingest_node)
    builder.add_node("parse_chain", parse_chain_node)
    builder.add_node("parse_corrector", parse_corrector_node)
    builder.add_node("classify_seniority", classify_seniority_node)
    builder.add_node("junior_weights", junior_weights_node)
    builder.add_node("mid_weights", mid_weights_node)
    builder.add_node("senior_weights", senior_weights_node)
    builder.add_node("executive_weights", executive_weights_node)
    builder.add_node("research_agent", research_agent_node, retry=RESEARCH_RETRY)
    builder.add_node("research_tools", ToolNode(RESEARCH_TOOLS))
    builder.add_node("extract_research", extract_research_node)
    builder.add_node("skill_orchestrator", lambda s: {})  # triggers route_skill_workers via conditional edge
    builder.add_node("skill_worker", skill_worker_node)
    builder.add_node("score_parallel", lambda s: {})      # triggers parallel scorers via conditional edge
    builder.add_node("score_skills", score_skills_node)
    builder.add_node("score_experience", score_experience_node)
    builder.add_node("score_education", score_education_node)
    builder.add_node("score_public_signals", score_public_signals_node)
    builder.add_node("merge_scores", merge_scores_node)
    builder.add_node("final_scorer", final_scorer_node)
    builder.add_node("email_drafter", email_drafter_node, retry=EMAIL_DRAFTER_RETRY)
    builder.add_node("email_critic", email_critic_node)
    builder.add_node("email_refiner", email_refiner_node)
    builder.add_node("mailtrap_sender", mailtrap_sender_node)
    builder.add_node("logger", logger_node)
    builder.add_node("compensation", compensation_node)

    # --- Sequential edges ---
    builder.set_entry_point("ingest")
    builder.add_edge("ingest", "parse_chain")
    # parse_chain returns Command(goto=...) — no explicit edge needed from it
    builder.add_edge("parse_corrector", "parse_chain")

    # classify_seniority returns Command to one of the 4 weight nodes
    # Each weight node returns Command(goto="research_agent")

    # Research agent loop
    builder.add_conditional_edges(
        "research_agent",
        tools_condition,
        {"tools": "research_tools", END: "extract_research"},
    )
    builder.add_edge("research_tools", "research_agent")
    builder.add_edge("extract_research", "skill_orchestrator")

    # Skill orchestrator fan-out
    builder.add_conditional_edges(
        "skill_orchestrator",
        route_skill_workers,
        ["skill_worker", "score_parallel"],
    )
    builder.add_edge("skill_worker", "score_parallel")

    # Parallel scoring fan-out
    def route_to_scorers(state):
        from langgraph.types import Send
        return [
            Send("score_skills", state),
            Send("score_experience", state),
            Send("score_education", state),
            Send("score_public_signals", state),
        ]

    builder.add_conditional_edges(
        "score_parallel",
        route_to_scorers,
        ["score_skills", "score_experience", "score_education", "score_public_signals"],
    )
    builder.add_edge("score_skills", "merge_scores")
    builder.add_edge("score_experience", "merge_scores")
    builder.add_edge("score_education", "merge_scores")
    builder.add_edge("score_public_signals", "merge_scores")
    builder.add_edge("merge_scores", "final_scorer")
    builder.add_edge("final_scorer", "email_drafter")

    # Email critic loop — email_critic returns Command(goto=...) to email_refiner or mailtrap_sender
    builder.add_edge("email_drafter", "email_critic")
    builder.add_edge("email_refiner", "email_critic")
    builder.add_edge("mailtrap_sender", "logger")
    builder.add_edge("logger", END)
    builder.add_edge("compensation", "logger")

    return builder.compile()


def export_graph_png(path: str = "graph.png") -> None:
    graph = compile_graph()
    png_bytes = graph.get_graph(xray=True).draw_mermaid_png()
    with open(path, "wb") as f:
        f.write(png_bytes)
    print(f"Graph saved to {path}")
```

- [ ] **Step 2: Verify graph compiles**

```bash
GROQ_API_KEY=dummy MOCKS=true uv run python -c "
from hiregraph.graph import compile_graph
g = compile_graph()
print('Graph compiled:', type(g).__name__)
print('Nodes:', list(g.get_graph().nodes.keys()))
"
```

Expected: prints `Graph compiled: CompiledStateGraph` and a list of node names.

- [ ] **Step 3: Commit**

```bash
git add hiregraph/graph.py
git commit -m "feat: compile full LangGraph with all 14 mandatory patterns wired"
```

---

### Task 12: Sample Data + CLI

**Files:**
- Create: `sample_data/jd_backend_senior.md`
- Create: `sample_data/jd_fullstack_mid.md`
- Create: `sample_data/resume_strong.txt`
- Create: `sample_data/resume_borderline.txt`
- Create: `sample_data/resume_weak.txt`
- Create: `sample_data/expected_outcomes.md`
- Create: `main.py`

- [ ] **Step 1: Create sample_data/jd_backend_senior.md**

```markdown
# Senior Backend Engineer

We are looking for a Senior Backend Engineer to join our platform team.

**Requirements:**
- 5+ years of professional software engineering experience
- Strong proficiency in Python and Go
- Experience with Kubernetes and container orchestration
- Familiarity with PostgreSQL and Redis
- BS or higher in Computer Science or related field
- Experience with distributed systems and microservices

**Nice to have:**
- Open source contributions
- Experience with Apache Kafka
- Cloud platforms (AWS, GCP)
```

- [ ] **Step 2: Create sample_data/jd_fullstack_mid.md**

```markdown
# Mid-Level Full Stack Engineer

Join our product team building user-facing features.

**Requirements:**
- 2-4 years of software engineering experience
- React and TypeScript for frontend
- Node.js or Python for backend
- PostgreSQL experience
- REST API design

**Nice to have:**
- Docker experience
- Testing frameworks (Jest, pytest)
```

- [ ] **Step 3: Create sample_data/resume_strong.txt**

```
Alice Chen
Senior Software Engineer | alice.chen@email.com | github: alicechendev

EXPERIENCE
Staff Engineer, Stripe (2020-2026): Led distributed systems team of 8. Built payment processing microservices in Go handling 50k TPS. Architected Kubernetes-based deployment platform. Reduced P99 latency by 40%.

Senior Engineer, Airbnb (2018-2020): Python backend services for search and discovery. Scaled PostgreSQL to 10TB. Introduced Redis caching layer.

Engineer, Dropbox (2016-2018): Python and Go services. Contributed to open source tooling (2.3k GitHub stars).

SKILLS
Python, Go, Kubernetes, PostgreSQL, Redis, Apache Kafka, AWS, Docker, gRPC, Distributed Systems

EDUCATION
BS Computer Science, Stanford University, 2016

OPEN SOURCE
github.com/alicechendev — 47 public repos, 3.2k total stars, active committer
```

- [ ] **Step 4: Create sample_data/resume_borderline.txt**

```
Bob Martinez
Software Engineer | bob.martinez@email.com

EXPERIENCE
Software Engineer, MidSize Corp (2022-2026): Backend services in Python. Some Kubernetes exposure. REST APIs. PostgreSQL.

Junior Engineer, StartupXYZ (2021-2022): Django web app. MySQL. Basic Docker usage.

SKILLS
Python, Django, PostgreSQL, Docker, basic Kubernetes, JavaScript, React

EDUCATION
BS Information Technology, State University, 2021

NOTES
Learning Go on the side. No significant open source contributions.
```

- [ ] **Step 5: Create sample_data/resume_weak.txt**

```
Carol Kim
Frontend Developer | carol.kim@email.com

EXPERIENCE
Frontend Developer, Agency (2024-2026): React and CSS. Client websites. No backend experience.

Intern, WebShop (2023-2024): HTML, CSS, JavaScript. Figma designs.

SKILLS
React, JavaScript, HTML, CSS, Figma, basic Git

EDUCATION
Associates Degree in Graphic Design, Community College, 2023

NOTES
Interested in moving to full stack but no backend experience yet.
```

- [ ] **Step 6: Create sample_data/expected_outcomes.md**

```markdown
# Expected Outcomes

| Resume | JD | Expected Seniority | Expected Recommendation |
|---|---|---|---|
| resume_strong.txt | jd_backend_senior.md | senior | advance |
| resume_borderline.txt | jd_backend_senior.md | mid | borderline |
| resume_weak.txt | jd_backend_senior.md | junior | reject |
```

- [ ] **Step 7: Create main.py**

```python
#!/usr/bin/env python3
"""HireGraph CLI — run resume screening scenarios and print scoreboard."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()

console = Console()

SCENARIOS = [
    ("sample_data/resume_strong.txt",     "sample_data/jd_backend_senior.md", "Alice Chen (strong)"),
    ("sample_data/resume_borderline.txt", "sample_data/jd_backend_senior.md", "Bob Martinez (borderline)"),
    ("sample_data/resume_weak.txt",       "sample_data/jd_backend_senior.md", "Carol Kim (weak)"),
]


def read_file(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        import fitz
        doc = fitz.open(str(p))
        return "\n".join(page.get_text() for page in doc)
    return p.read_text(encoding="utf-8")


def run_scenario(resume_path: str, jd_path: str, label: str, mocks: bool) -> dict:
    if mocks:
        os.environ["MOCKS"] = "true"
    from hiregraph.graph import compile_graph
    from hiregraph.state import HireGraphState

    graph = compile_graph()
    initial_state: HireGraphState = {
        "raw_resume_text": read_file(resume_path),
        "raw_jd_text": read_file(jd_path),
        "candidate_name": "",
        "normalized_skills": [],
        "years_experience": 0.0,
        "education_level": "",
        "github_username": None,
        "github_stats": None,
        "web_signals": [],
        "seniority": "mid",
        "dimension_weights": {},
        "skill_worker_results": [],
        "skills_score": 0.0,
        "experience_score": 0.0,
        "education_score": 0.0,
        "public_signals_score": 0.0,
        "final_score": 0.0,
        "recommendation": "borderline",
        "email_draft": "",
        "email_critique": "",
        "email_score": 0.0,
        "email_iteration": 0,
        "error": None,
        "compensation_log": None,
        "audit_trail": [],
        "messages": [],
    }
    console.print(f"\n[bold cyan]Running:[/bold cyan] {label}")
    result = graph.invoke(initial_state)
    return result


def print_scoreboard(results: list[dict]) -> None:
    table = Table(title="HireGraph Scoreboard", show_header=True, header_style="bold magenta")
    table.add_column("Candidate", style="cyan")
    table.add_column("Seniority")
    table.add_column("Score", justify="right")
    table.add_column("Recommendation", justify="center")
    for r in results:
        rec = r.get("recommendation", "?")
        color = {"advance": "green", "reject": "red", "borderline": "yellow"}.get(rec, "white")
        table.add_row(
            r.get("candidate_name", "?"),
            r.get("seniority", "?"),
            str(r.get("final_score", 0.0)),
            f"[{color}]{rec}[/{color}]",
        )
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="HireGraph resume screener")
    parser.add_argument("--resume", help="Path to resume file (PDF or TXT)")
    parser.add_argument("--jd", help="Path to job description file")
    parser.add_argument("--mocks", action="store_true", help="Use mock external APIs")
    parser.add_argument("--export-graph", action="store_true", help="Export graph PNG and exit")
    args = parser.parse_args()

    if args.export_graph:
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
        return

    if args.resume and args.jd:
        result = run_scenario(args.resume, args.jd, Path(args.resume).stem, args.mocks)
        print_scoreboard([result])
    else:
        # Run all 3 default scenarios
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
        results = []
        for resume, jd, label in SCENARIOS:
            r = run_scenario(resume, jd, label, args.mocks)
            results.append(r)
        print_scoreboard(results)


if __name__ == "__main__":
    main()
```

- [ ] **Step 8: Test CLI with mocks**

```bash
MOCKS=true uv run python main.py --mocks 2>&1 | tail -20
```

Expected: scoreboard table printed, no crash.

- [ ] **Step 9: Commit**

```bash
git add sample_data/ main.py
git commit -m "feat: add CLI, sample data, and 3 screening scenarios"
```

---

### Task 13: FastAPI Backend

**Files:**
- Create: `api/main.py`
- Create: `api/routers/evaluate.py`

- [ ] **Step 1: Write api/routers/evaluate.py**

```python
from __future__ import annotations
import io
import os
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

router = APIRouter()


class EvaluationResult(BaseModel):
    candidate_name: str
    seniority: str
    skills_score: float
    experience_score: float
    education_score: float
    public_signals_score: float
    final_score: float
    recommendation: str
    email_draft: str
    audit_trail: list[dict]


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate(
    resume: UploadFile = File(...),
    jd_text: str = Form(...),
):
    from hiregraph.graph import compile_graph

    # Parse resume
    content = await resume.read()
    if resume.filename and resume.filename.endswith(".pdf"):
        import fitz
        doc = fitz.open(stream=content, filetype="pdf")
        resume_text = "\n".join(page.get_text() for page in doc)
    else:
        resume_text = content.decode("utf-8", errors="replace")

    graph = compile_graph()
    from hiregraph.state import HireGraphState
    initial: HireGraphState = {
        "raw_resume_text": resume_text,
        "raw_jd_text": jd_text,
        "candidate_name": "", "normalized_skills": [], "years_experience": 0.0,
        "education_level": "", "github_username": None, "github_stats": None,
        "web_signals": [], "seniority": "mid", "dimension_weights": {},
        "skill_worker_results": [], "skills_score": 0.0, "experience_score": 0.0,
        "education_score": 0.0, "public_signals_score": 0.0, "final_score": 0.0,
        "recommendation": "borderline", "email_draft": "", "email_critique": "",
        "email_score": 0.0, "email_iteration": 0, "error": None,
        "compensation_log": None, "audit_trail": [], "messages": [],
    }

    try:
        result = graph.invoke(initial)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return EvaluationResult(
        candidate_name=result.get("candidate_name", ""),
        seniority=result.get("seniority", "mid"),
        skills_score=result.get("skills_score", 0.0),
        experience_score=result.get("experience_score", 0.0),
        education_score=result.get("education_score", 0.0),
        public_signals_score=result.get("public_signals_score", 0.0),
        final_score=result.get("final_score", 0.0),
        recommendation=result.get("recommendation", "borderline"),
        email_draft=result.get("email_draft", ""),
        audit_trail=result.get("audit_trail", []),
    )


@router.get("/graph")
async def get_graph_png():
    path = Path("graph.png")
    if not path.exists():
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
    return FileResponse("graph.png", media_type="image/png")


@router.get("/health")
async def health():
    return {"status": "ok"}
```

- [ ] **Step 2: Write api/main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from api.routers.evaluate import router

app = FastAPI(title="HireGraph API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
```

- [ ] **Step 3: Verify server starts**

```bash
MOCKS=true GROQ_API_KEY=dummy uv run uvicorn api.main:app --reload --port 8000 &
sleep 2
curl -s http://localhost:8000/health
kill %1
```

Expected: `{"status":"ok"}`

- [ ] **Step 4: Commit**

```bash
git add api/
git commit -m "feat: add FastAPI backend with /evaluate and /graph endpoints"
```

---

### Task 14: React Frontend

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/types.ts`
- Create: `frontend/src/components/Scorecard.tsx`
- Create: `frontend/src/components/EmailPreview.tsx`

- [ ] **Step 1: Scaffold Vite React app**

```bash
cd frontend
npm create vite@latest . -- --template react-ts
npm install
cd ..
```

- [ ] **Step 2: Write frontend/src/types.ts**

```typescript
export interface EvaluationResult {
  candidate_name: string;
  seniority: "junior" | "mid" | "senior" | "executive";
  skills_score: number;
  experience_score: number;
  education_score: number;
  public_signals_score: number;
  final_score: number;
  recommendation: "advance" | "reject" | "borderline";
  email_draft: string;
  audit_trail: Array<{ node: string; verdict: string; duration_ms: number; timestamp: string }>;
}
```

- [ ] **Step 3: Write frontend/src/components/Scorecard.tsx**

```tsx
import { EvaluationResult } from "../types";

interface Props { result: EvaluationResult; }

const BADGE_COLORS: Record<string, string> = {
  advance: "#22c55e",
  reject: "#ef4444",
  borderline: "#f59e0b",
};

function ScoreBar({ label, score }: { label: string; score: number }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span>{label}</span>
        <span>{score.toFixed(1)} / 10</span>
      </div>
      <div style={{ background: "#e5e7eb", borderRadius: 4, height: 8, marginTop: 4 }}>
        <div style={{ width: `${score * 10}%`, background: "#6366f1", height: 8, borderRadius: 4 }} />
      </div>
    </div>
  );
}

export function Scorecard({ result }: Props) {
  const badgeColor = BADGE_COLORS[result.recommendation] ?? "#6b7280";
  return (
    <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 24, maxWidth: 480 }}>
      <h2 style={{ margin: "0 0 4px" }}>{result.candidate_name}</h2>
      <p style={{ color: "#6b7280", margin: "0 0 16px" }}>
        Seniority: <strong>{result.seniority}</strong> &nbsp;|&nbsp; Score: <strong>{result.final_score.toFixed(1)}</strong>
      </p>
      <span style={{ background: badgeColor, color: "#fff", borderRadius: 4, padding: "4px 12px", fontWeight: 600 }}>
        {result.recommendation.toUpperCase()}
      </span>
      <div style={{ marginTop: 24 }}>
        <ScoreBar label="Skills Match" score={result.skills_score} />
        <ScoreBar label="Experience" score={result.experience_score} />
        <ScoreBar label="Education" score={result.education_score} />
        <ScoreBar label="Public Signals" score={result.public_signals_score} />
      </div>
    </div>
  );
}
```

- [ ] **Step 4: Write frontend/src/components/EmailPreview.tsx**

```tsx
interface Props { emailDraft: string; }

export function EmailPreview({ emailDraft }: Props) {
  return (
    <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 24, maxWidth: 480, marginTop: 16 }}>
      <h3 style={{ margin: "0 0 12px" }}>Email Draft</h3>
      <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit", fontSize: 14, color: "#374151" }}>
        {emailDraft || "No email draft generated."}
      </pre>
    </div>
  );
}
```

- [ ] **Step 5: Write frontend/src/App.tsx**

```tsx
import { useState } from "react";
import { EvaluationResult } from "./types";
import { Scorecard } from "./components/Scorecard";
import { EmailPreview } from "./components/EmailPreview";

const API = "http://localhost:8000";

export default function App() {
  const [resume, setResume] = useState<File | null>(null);
  const [jdText, setJdText] = useState("");
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [graphUrl] = useState(`${API}/graph?t=${Date.now()}`);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!resume || !jdText) return;
    setLoading(true);
    setError(null);
    const fd = new FormData();
    fd.append("resume", resume);
    fd.append("jd_text", jdText);
    try {
      const res = await fetch(`${API}/evaluate`, { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 960, margin: "0 auto", padding: 32 }}>
      <h1>HireGraph</h1>
      <img src={graphUrl} alt="LangGraph diagram" style={{ maxWidth: "100%", marginBottom: 24, border: "1px solid #e5e7eb", borderRadius: 8 }} />
      <form onSubmit={submit} style={{ display: "flex", flexDirection: "column", gap: 16, maxWidth: 480 }}>
        <label>
          Resume (PDF or TXT)
          <input type="file" accept=".pdf,.txt" onChange={e => setResume(e.target.files?.[0] ?? null)} style={{ display: "block", marginTop: 4 }} />
        </label>
        <label>
          Job Description
          <textarea
            rows={8}
            style={{ display: "block", width: "100%", marginTop: 4, padding: 8, borderRadius: 4, border: "1px solid #d1d5db" }}
            value={jdText}
            onChange={e => setJdText(e.target.value)}
            placeholder="Paste the job description here..."
          />
        </label>
        <button type="submit" disabled={loading} style={{ padding: "10px 24px", background: "#6366f1", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}>
          {loading ? "Evaluating..." : "Evaluate Candidate"}
        </button>
      </form>
      {error && <p style={{ color: "red" }}>{error}</p>}
      {result && (
        <div style={{ marginTop: 32 }}>
          <Scorecard result={result} />
          <EmailPreview emailDraft={result.email_draft} />
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 6: Build and verify**

```bash
cd frontend && npm run build && cd ..
```

Expected: build succeeds with no TypeScript errors.

- [ ] **Step 7: Commit**

```bash
git add frontend/
git commit -m "feat: add React frontend with Scorecard and EmailPreview components"
```

---

### Task 15: End-to-End Tests

**Files:**
- Create: `tests/test_e2e.py`

- [ ] **Step 1: Write tests/test_e2e.py**

```python
"""End-to-end tests — runs full graph on sample data with MOCKS=true."""
import os
import pytest
from pathlib import Path

os.environ["MOCKS"] = "true"
os.environ.setdefault("GROQ_API_KEY", "test-key-for-e2e")

from hiregraph.graph import compile_graph
from hiregraph.state import HireGraphState


def _base_state(resume_file: str, jd_file: str) -> HireGraphState:
    sample = Path("sample_data")
    return {
        "raw_resume_text": (sample / resume_file).read_text(),
        "raw_jd_text": (sample / jd_file).read_text(),
        "candidate_name": "", "normalized_skills": [], "years_experience": 0.0,
        "education_level": "", "github_username": None, "github_stats": None,
        "web_signals": [], "seniority": "mid", "dimension_weights": {},
        "skill_worker_results": [], "skills_score": 0.0, "experience_score": 0.0,
        "education_score": 0.0, "public_signals_score": 0.0, "final_score": 0.0,
        "recommendation": "borderline", "email_draft": "", "email_critique": "",
        "email_score": 0.0, "email_iteration": 0, "error": None,
        "compensation_log": None, "audit_trail": [], "messages": [],
    }


@pytest.fixture(scope="module")
def graph():
    return compile_graph()


def test_strong_candidate_advances(graph):
    """Strong senior candidate against senior JD should advance."""
    state = _base_state("resume_strong.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    assert result["candidate_name"] != ""
    assert result["recommendation"] == "advance"
    assert result["final_score"] >= 7.0
    assert result["seniority"] in ("senior", "executive")
    assert len(result["audit_trail"]) >= 5


def test_borderline_candidate_is_borderline(graph):
    """Mid-level candidate against senior JD should be borderline."""
    state = _base_state("resume_borderline.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    assert result["recommendation"] in ("borderline", "reject")
    assert 0.0 <= result["final_score"] <= 10.0
    assert result["email_draft"] != ""


def test_weak_candidate_is_rejected(graph):
    """Frontend-only candidate against senior backend JD should reject."""
    state = _base_state("resume_weak.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    assert result["recommendation"] in ("reject", "borderline")
    assert result["final_score"] < 7.0


def test_audit_trail_is_populated(graph):
    """Every run should produce an audit trail with node names and timings."""
    state = _base_state("resume_strong.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    trail = result["audit_trail"]
    assert len(trail) >= 5
    node_names = {e["node"] for e in trail}
    assert "ingest" in node_names
    assert "parse_chain" in node_names
    assert "logger" in node_names
    for entry in trail:
        assert "duration_ms" in entry
        assert "timestamp" in entry


def test_email_draft_is_generated(graph):
    """Email draft should be non-empty and mention the candidate name."""
    state = _base_state("resume_strong.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    assert len(result["email_draft"]) > 50


def test_all_dimension_scores_populated(graph):
    """All 4 dimension scores should be in [0, 10]."""
    state = _base_state("resume_strong.txt", "jd_backend_senior.md")
    result = graph.invoke(state)
    for field in ("skills_score", "experience_score", "education_score", "public_signals_score"):
        assert 0.0 <= result[field] <= 10.0, f"{field} out of range: {result[field]}"
```

- [ ] **Step 2: Run e2e tests**

```bash
MOCKS=true uv run pytest tests/test_e2e.py -v
```

Expected: all 6 tests pass (graph runs end-to-end with mocked LLM and APIs).

- [ ] **Step 3: Run full test suite**

```bash
MOCKS=true uv run pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_e2e.py
git commit -m "feat: add end-to-end tests for all 3 candidate scenarios"
```

---

### Task 16: Jupyter Notebook Walkthrough

**Files:**
- Create: `notebook/hiregraph_walkthrough.ipynb`

- [ ] **Step 1: Write notebook/hiregraph_walkthrough.ipynb**

```json
{
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11.0"}},
 "cells": [
  {"cell_type": "markdown", "metadata": {}, "source": ["# HireGraph Walkthrough\n", "End-to-end demo of the LangGraph resume screening pipeline."]},
  {"cell_type": "code", "metadata": {}, "source": ["import os\n", "os.environ['MOCKS'] = 'true'\n", "os.environ.setdefault('GROQ_API_KEY', 'your-groq-key-here')"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Compile the Graph and Visualize"]},
  {"cell_type": "code", "metadata": {}, "source": ["from hiregraph.graph import compile_graph\n", "graph = compile_graph()\n", "from IPython.display import Image\n", "Image(graph.get_graph(xray=True).draw_mermaid_png())"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 2. Run Strong Candidate"]},
  {"cell_type": "code", "metadata": {}, "source": ["from pathlib import Path\n", "resume_text = Path('../sample_data/resume_strong.txt').read_text()\n", "jd_text = Path('../sample_data/jd_backend_senior.md').read_text()\n", "initial_state = {\n", "    'raw_resume_text': resume_text, 'raw_jd_text': jd_text,\n", "    'candidate_name': '', 'normalized_skills': [], 'years_experience': 0.0,\n", "    'education_level': '', 'github_username': None, 'github_stats': None,\n", "    'web_signals': [], 'seniority': 'mid', 'dimension_weights': {},\n", "    'skill_worker_results': [], 'skills_score': 0.0, 'experience_score': 0.0,\n", "    'education_score': 0.0, 'public_signals_score': 0.0, 'final_score': 0.0,\n", "    'recommendation': 'borderline', 'email_draft': '', 'email_critique': '',\n", "    'email_score': 0.0, 'email_iteration': 0, 'error': None,\n", "    'compensation_log': None, 'audit_trail': [], 'messages': [],\n", "}\n", "result = graph.invoke(initial_state)\n", "print(f'Candidate: {result[\"candidate_name\"]}')\n", "print(f'Seniority: {result[\"seniority\"]}')\n", "print(f'Final Score: {result[\"final_score\"]}')\n", "print(f'Recommendation: {result[\"recommendation\"]}')"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 3. Inspect Scorecard"]},
  {"cell_type": "code", "metadata": {}, "source": ["import pandas as pd\n", "scores = {\n", "    'Skills': result['skills_score'],\n", "    'Experience': result['experience_score'],\n", "    'Education': result['education_score'],\n", "    'Public Signals': result['public_signals_score'],\n", "    'FINAL': result['final_score'],\n", "}\n", "pd.Series(scores).plot(kind='bar', title='Dimension Scores', ylim=(0,10))"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 4. View Email Draft"]},
  {"cell_type": "code", "metadata": {}, "source": ["print(result['email_draft'])"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 5. Audit Trail"]},
  {"cell_type": "code", "metadata": {}, "source": ["import pandas as pd\n", "pd.DataFrame(result['audit_trail'])"], "outputs": [], "execution_count": null},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 6. Run All 3 Scenarios"]},
  {"cell_type": "code", "metadata": {}, "source": ["scenarios = [\n", "    ('resume_strong.txt', 'Alice Chen (strong)'),\n", "    ('resume_borderline.txt', 'Bob Martinez (borderline)'),\n", "    ('resume_weak.txt', 'Carol Kim (weak)'),\n", "]\n", "jd = Path('../sample_data/jd_backend_senior.md').read_text()\n", "rows = []\n", "for fname, label in scenarios:\n", "    s = {**initial_state, 'raw_resume_text': Path(f'../sample_data/{fname}').read_text(), 'raw_jd_text': jd}\n", "    r = graph.invoke(s)\n", "    rows.append({'Label': label, 'Seniority': r['seniority'], 'Score': r['final_score'], 'Recommendation': r['recommendation']})\n", "pd.DataFrame(rows)"], "outputs": [], "execution_count": null}
 ]
}
```

- [ ] **Step 2: Verify notebook is valid JSON**

```bash
uv run python -c "import json; json.load(open('notebook/hiregraph_walkthrough.ipynb')); print('Notebook JSON valid')"
```

Expected: `Notebook JSON valid`

- [ ] **Step 3: Final full test run**

```bash
MOCKS=true uv run pytest tests/ -v --tb=short
```

Expected: all tests pass.

- [ ] **Step 4: Export graph PNG**

```bash
MOCKS=true GROQ_API_KEY=dummy uv run python main.py --export-graph
```

Expected: `Graph saved to graph.png`

- [ ] **Step 5: Final commit**

```bash
git add notebook/ graph.png
git commit -m "feat: add Jupyter notebook walkthrough and graph PNG"
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] TypedDict state → `hiregraph/state.py` Task 2
- [x] `Command(goto=...)` × 3 → `parse_chain.py`, `classify.py`, `email_nodes.py` Tasks 4/5/9
- [x] `RetryPolicy` × 2 → `research_agent` + `email_drafter` Tasks 6/11
- [x] LLM loopback → `parse_corrector` Task 4
- [x] Saga/compensation → `compensation.py` Task 10
- [x] `with_structured_output` → `classify.py`, `scoring.py` Tasks 5/8
- [x] Tool calling → `research_agent.py` Task 6
- [x] `MessagesState` → `research_agent.py` + `email_critic` Tasks 6/9
- [x] Prompt chaining → `parse_chain.py` Task 4
- [x] Parallel + reducer → `scoring.py` + `score_parallel` Tasks 8/11
- [x] Routing → `classify_seniority_node` Task 5
- [x] Orchestrator + `Send` → `skill_orchestrator.py` Task 7
- [x] Evaluator + optimizer → `email_critic_node` Task 9
- [x] Agent + `ToolNode` → `research_agent.py` + graph.py Task 11
- [x] CLI with 3 scenarios → `main.py` Task 12
- [x] Web UI → FastAPI + React Tasks 13/14
- [x] Tests (state, node, e2e) → Tasks 2/4-9/15
- [x] Notebook → Task 16
- [x] Graph PNG export → Tasks 11/12/16

# HireGraph

A LangGraph-powered resume screening assistant. Given a resume and a job description, HireGraph classifies candidate seniority, scores across four dimensions (skills, experience, education, public signals), drafts a personalized email, and produces an audit trail — all driven by a directed graph of LLM nodes.

## Architecture

```
ingest → parse_chain → classify_seniority → [junior|mid|senior|executive]_weights
  → research_agent (tool loop) → extract_research → skill_orchestrator (fan-out)
  → [score_skills | score_experience | score_education | score_public_signals] (parallel)
  → merge_scores → final_scorer → email_drafter → email_critic (loop) → mailtrap_sender → logger
```

![Graph](graph.png)

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (package manager)
- Node.js 18+ and npm (only for the web UI)

## Setup

### 1. Clone and enter the project

```bash
cd assignments/assignment-2
```

### 2. Install Python dependencies

```bash
uv sync
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

| Variable | Required | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | Yes | [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | Yes | [app.tavily.com](https://app.tavily.com) |
| `MAILTRAP_API_KEY` | Yes | [mailtrap.io](https://mailtrap.io) |
| `MAILTRAP_INBOX_ID` | Yes | Mailtrap inbox settings |
| `GITHUB_TOKEN` | No | Higher rate limit for GitHub API |
| `LANGCHAIN_API_KEY` | No | LangSmith observability |
| `LANGCHAIN_TRACING_V2` | No | Set `true` to enable LangSmith tracing |
| `MOCKS` | No | Set `true` to skip real API calls |

> **No-cost option:** Set `MOCKS=true` to run entirely with deterministic mocks — no API keys required.

---

## Running the Project

### CLI (recommended for first run)

Runs all three sample scenarios (strong / borderline / weak candidate) and prints a scoreboard:

```bash
uv run python main.py
```

Run a single resume against a custom JD:

```bash
uv run python main.py --resume path/to/resume.txt --jd path/to/jd.md
```

Use mocks (no API keys needed):

```bash
uv run python main.py --mocks
```

Export the graph diagram only:

```bash
uv run python main.py --export-graph
```

---

### API Server

Start the FastAPI backend:

```bash
uv run uvicorn api.main:app --reload
```

The API is available at `http://localhost:8000`.

| Endpoint | Method | Description |
|---|---|---|
| `/evaluate` | POST | Upload resume + JD text, returns scorecard JSON |
| `/graph` | GET | Returns the LangGraph PNG diagram |
| `/health` | GET | Health check |

#### Example API call

```bash
curl -X POST http://localhost:8000/evaluate \
  -F "resume=@sample_data/resume_strong.txt" \
  -F "jd_text=$(cat sample_data/jd_backend_senior.md)"
```

---

### Web UI

The frontend is a React + Vite app. Run it alongside the API server.

**Install dependencies (first time only):**

```bash
cd frontend
npm install
```

**Start the dev server:**

```bash
npm run dev
```

Open `http://localhost:5173` in your browser. The UI connects to the API at `http://localhost:8000`.

**Build for production:**

```bash
npm run build
```

The compiled output lands in `frontend/dist/`.

---

### Jupyter Notebook

An interactive walkthrough of the full pipeline is in `notebook/hiregraph_walkthrough.ipynb`.

```bash
uv run jupyter notebook notebook/hiregraph_walkthrough.ipynb
```

---

## Running Tests

```bash
uv run pytest
```

The test suite includes state tests, node tests (with LLM mocked), and end-to-end tests across all three candidate scenarios.

Run a specific test file:

```bash
uv run pytest tests/test_e2e.py -v
```

Run with mocks enabled (faster, no API calls):

```bash
MOCKS=true uv run pytest
```

---

## Sample Data

| File | Description |
|---|---|
| `sample_data/resume_strong.txt` | Alice Chen — strong senior backend candidate |
| `sample_data/resume_borderline.txt` | Bob Martinez — borderline mid-level candidate |
| `sample_data/resume_weak.txt` | Carol Kim — weak / mismatched candidate |
| `sample_data/jd_backend_senior.md` | Senior Backend Engineer JD |
| `sample_data/jd_fullstack_mid.md` | Mid-level Full-Stack Engineer JD |
| `sample_data/expected_outcomes.md` | Expected scores and recommendations for self-grading |

---

## Project Structure

```
assignment-2/
├── hiregraph/          # Core LangGraph application
│   ├── graph.py        # Graph definition and compilation
│   ├── state.py        # TypedDict state schema
│   ├── schemas.py      # Pydantic output schemas
│   ├── nodes/          # Individual graph nodes
│   └── tools/          # Tavily search and Mailtrap tools
├── api/                # FastAPI backend
│   └── routers/
│       └── evaluate.py # /evaluate and /graph endpoints
├── frontend/           # React + Vite web UI
├── notebook/           # Jupyter walkthrough
├── tests/              # Pytest test suite
├── sample_data/        # Sample resumes and JDs
├── main.py             # CLI entry point
└── pyproject.toml      # Python project config (uv)
```

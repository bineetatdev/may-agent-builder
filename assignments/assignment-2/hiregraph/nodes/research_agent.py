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

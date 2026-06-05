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

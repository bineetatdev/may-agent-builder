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


def _weights_node(seniority: str):
    def node(state: HireGraphState) -> dict:
        start = time.time()
        return {
            "dimension_weights": WEIGHTS[seniority],
            "audit_trail": [_audit(f"{seniority}_weights", "ok", start)],
        }
    node.__name__ = f"{seniority}_weights_node"
    return node


junior_weights_node = _weights_node("junior")
mid_weights_node = _weights_node("mid")
senior_weights_node = _weights_node("senior")
executive_weights_node = _weights_node("executive")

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
        send_candidate_email(to_email=to_email, candidate_name=name, body=state.get("email_draft", ""))
        return {"audit_trail": [_audit("mailtrap_sender", f"sent to {to_email}", start)]}
    except Exception as exc:
        return {"audit_trail": [_audit("mailtrap_sender", f"send failed: {exc}", start)]}

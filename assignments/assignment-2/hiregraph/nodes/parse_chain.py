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

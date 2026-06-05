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
    """Heuristic: pull capitalized tech words from JD. Falls back to empty list."""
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

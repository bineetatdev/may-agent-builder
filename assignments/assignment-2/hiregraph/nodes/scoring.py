from __future__ import annotations
import re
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

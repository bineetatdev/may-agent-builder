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

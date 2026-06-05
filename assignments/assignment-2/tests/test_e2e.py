"""End-to-end tests — runs full graph on sample data with mocked LLM."""
import os
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("GROQ_API_KEY", "test-key-e2e")
os.environ["MOCKS"] = "true"


def _base_state(resume_file: str, jd_file: str) -> dict:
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


def _make_mock_llm():
    from hiregraph.schemas import (
        ResumeData, NormalizedSkills, ExperienceData, SeniorityClassification,
        ResearchSummary, SkillMatch, EmailScore,
    )
    from langchain_core.messages import AIMessage

    resume_data = ResumeData(
        candidate_name="Test Candidate", raw_skills=["Python", "Go"],
        education_level="BS Computer Science", github_username="testdev",
        work_history_summary="8 years backend at top companies",
    )
    norm_skills = NormalizedSkills(skills=["Python", "Go", "Kubernetes"])
    exp_data = ExperienceData(years_experience=8.0, most_recent_role="Senior Engineer", domain_tags=["backend"])
    seniority = SeniorityClassification(seniority="senior", reasoning="8 years backend")
    research_ai = AIMessage(content="Found GitHub profile with 15 repos and 100 stars.")
    research_summary = ResearchSummary(
        github_username="testdev", github_public_repos=15, github_stars_total=100,
        github_recent_active=True, web_signals=["Conference speaker"],
    )
    email_draft_resp = MagicMock()
    email_draft_resp.content = "Dear Test Candidate, we are pleased to advance your application..."
    email_score = EmailScore(score=9.0, critique="Excellent", tone_feedback="warm", personalization_feedback="specific", clarity_feedback="clear")
    skill_match = SkillMatch(skill="Python", match_score=9.0, evidence="direct match")

    # 8 skill_match entries cover all skill workers spawned from the JD (up to 8 skills extracted)
    skill_matches = [SkillMatch(skill="Python", match_score=9.0, evidence="direct match")] * 8
    responses = [resume_data, norm_skills, exp_data, seniority, research_ai, research_summary, *skill_matches, email_draft_resp, email_score]
    call_count = [0]

    def _invoke(*args, **kwargs):
        n = call_count[0]
        call_count[0] += 1
        return responses[n] if n < len(responses) else email_draft_resp

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = _invoke
    mock_llm.with_structured_output.return_value = mock_llm
    mock_llm.bind_tools.return_value = mock_llm
    return mock_llm


@pytest.fixture(scope="module")
def graph():
    from hiregraph.graph import compile_graph
    return compile_graph()


def _run(graph, resume_file: str, jd_file: str = "jd_backend_senior.md") -> dict:
    mock_llm = _make_mock_llm()
    state = _base_state(resume_file, jd_file)
    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm), \
         patch("hiregraph.nodes.classify._get_llm", return_value=mock_llm), \
         patch("hiregraph.nodes.research_agent._get_llm", return_value=mock_llm), \
         patch("hiregraph.nodes.skill_orchestrator._get_llm", return_value=mock_llm), \
         patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        return graph.invoke(state)


def test_strong_candidate_advances(graph):
    result = _run(graph, "resume_strong.txt")
    assert result["candidate_name"] != ""
    assert result["recommendation"] == "advance"
    assert result["final_score"] >= 7.0
    assert result["seniority"] == "senior"
    assert len(result["audit_trail"]) >= 5


def test_borderline_candidate_completes(graph):
    result = _run(graph, "resume_borderline.txt")
    assert result["recommendation"] in ("advance", "borderline", "reject")
    assert 0.0 <= result["final_score"] <= 10.0
    assert result["email_draft"] != ""


def test_weak_candidate_completes(graph):
    result = _run(graph, "resume_weak.txt")
    assert result["recommendation"] in ("reject", "borderline", "advance")
    assert 0.0 <= result["final_score"] <= 10.0


def test_audit_trail_covers_all_major_nodes(graph):
    result = _run(graph, "resume_strong.txt")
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
    result = _run(graph, "resume_strong.txt")
    assert len(result["email_draft"]) > 10


def test_all_dimension_scores_in_range(graph):
    result = _run(graph, "resume_strong.txt")
    for field in ("skills_score", "experience_score", "education_score", "public_signals_score"):
        assert 0.0 <= result[field] <= 10.0, f"{field} out of range: {result[field]}"

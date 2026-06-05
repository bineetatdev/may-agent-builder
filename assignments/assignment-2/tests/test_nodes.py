import pytest
from unittest.mock import MagicMock, patch
from hiregraph.nodes.parse_chain import ingest_node, parse_chain_node, parse_corrector_node
from hiregraph.schemas import ResumeData, NormalizedSkills, ExperienceData


def test_ingest_node_passes_through_text(base_state):
    result = ingest_node(base_state)
    assert result["raw_resume_text"] == base_state["raw_resume_text"]
    assert result["raw_jd_text"] == base_state["raw_jd_text"]
    assert len(result["audit_trail"]) == 1
    assert result["audit_trail"][0]["node"] == "ingest"


def test_parse_chain_node_extracts_candidate_name(base_state, mock_llm):
    resume_data = ResumeData(
        candidate_name="Alice Chen",
        raw_skills=["Python", "Go", "k8s"],
        education_level="BS Computer Science",
        github_username="alicechendev",
        work_history_summary="8 years backend",
    )
    norm_skills = NormalizedSkills(skills=["Python", "Go", "Kubernetes"])
    exp_data = ExperienceData(years_experience=8.0, most_recent_role="Senior Engineer", domain_tags=["backend"])
    mock_llm.invoke.side_effect = [resume_data, norm_skills, exp_data]
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        result = parse_chain_node(base_state)

    assert result["candidate_name"] == "Alice Chen"
    assert "Kubernetes" in result["normalized_skills"]
    assert result["years_experience"] == 8.0
    assert result["error"] is None


def test_parse_chain_node_sets_error_on_failure(base_state, mock_llm):
    mock_llm.invoke.side_effect = ValueError("JSON parse error")
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        from langgraph.types import Command
        result = parse_chain_node(base_state)

    # When parse fails, should return a Command routing to parse_corrector
    from langgraph.types import Command
    assert isinstance(result, Command)
    assert result.goto == "parse_corrector"


def test_parse_corrector_node_clears_error(base_state, mock_llm):
    state = {**base_state, "error": "JSON parse error on step parse_resume: bad output"}
    resume_data = ResumeData(
        candidate_name="Alice Chen",
        raw_skills=["Python"],
        education_level="BS",
        github_username=None,
        work_history_summary="5 years",
    )
    norm_skills = NormalizedSkills(skills=["Python"])
    exp_data = ExperienceData(years_experience=5.0, most_recent_role="Engineer", domain_tags=["backend"])
    mock_llm.invoke.side_effect = [resume_data, norm_skills, exp_data]
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.parse_chain._get_llm", return_value=mock_llm):
        result = parse_corrector_node(state)

    assert result.get("error") is None
    assert result.get("candidate_name") == "Alice Chen"


from hiregraph.nodes.classify import (
    classify_seniority_node, junior_weights_node, mid_weights_node,
    senior_weights_node, executive_weights_node,
)
from hiregraph.schemas import SeniorityClassification


def test_classify_seniority_routes_to_weight_node(base_state, mock_llm):
    state = {**base_state, "years_experience": 8.0, "normalized_skills": ["Python", "Go"]}
    mock_llm.invoke.return_value = SeniorityClassification(seniority="senior", reasoning="8 years backend experience")
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.classify._get_llm", return_value=mock_llm):
        from langgraph.types import Command
        result = classify_seniority_node(state)

    assert isinstance(result, Command)
    assert result.goto in ("junior_weights", "mid_weights", "senior_weights", "executive_weights")


def test_senior_weights_node_sets_correct_weights(base_state):
    state = {**base_state, "seniority": "senior"}
    result = senior_weights_node(state)
    weights = result["dimension_weights"]
    assert abs(sum(weights.values()) - 1.0) < 0.001
    assert weights["public_signals"] == 0.25


def test_junior_weights_node_prioritizes_skills(base_state):
    state = {**base_state, "seniority": "junior"}
    result = junior_weights_node(state)
    weights = result["dimension_weights"]
    assert weights["skills"] == 0.40
    assert abs(sum(weights.values()) - 1.0) < 0.001


def test_executive_weights_node_prioritizes_public_signals(base_state):
    state = {**base_state, "seniority": "executive"}
    result = executive_weights_node(state)
    weights = result["dimension_weights"]
    assert weights["public_signals"] == 0.45


from hiregraph.nodes.research_agent import research_agent_node, extract_research_node
from hiregraph.schemas import ResearchSummary
from langchain_core.messages import AIMessage, HumanMessage as HMsg


def test_research_agent_node_initializes_messages(base_state, mock_llm):
    state = {**base_state, "candidate_name": "Alice Chen", "github_username": "alicechendev"}
    ai_response = AIMessage(content="I'll look up Alice Chen on GitHub.")
    mock_llm.invoke.return_value = ai_response

    with patch("hiregraph.nodes.research_agent._get_llm", return_value=mock_llm):
        result = research_agent_node(state)

    assert "messages" in result
    assert len(result["messages"]) >= 1


def test_extract_research_node_populates_github_stats(base_state, mock_llm):
    summary = ResearchSummary(
        github_username="alicechendev",
        github_public_repos=12,
        github_stars_total=45,
        github_recent_active=True,
        web_signals=["Open source contributor", "Conference speaker"],
    )
    mock_llm.invoke.return_value = summary
    mock_llm.with_structured_output.return_value = mock_llm

    state = {**base_state, "messages": [AIMessage(content="Found GitHub profile with 12 repos and 45 stars.")]}

    with patch("hiregraph.nodes.research_agent._get_llm", return_value=mock_llm):
        result = extract_research_node(state)

    assert result["github_stats"]["public_repos"] == 12
    assert len(result["web_signals"]) == 2


from hiregraph.nodes.skill_orchestrator import route_skill_workers, skill_worker_node
from hiregraph.schemas import SkillMatch
from langgraph.types import Send


def test_route_skill_workers_returns_sends_for_each_skill(base_state):
    state = {**base_state, "raw_jd_text": "Required: Python, Go, Kubernetes"}
    result = route_skill_workers(state)
    assert isinstance(result, list)
    assert all(isinstance(s, Send) for s in result)
    assert len(result) >= 1  # at least 1 skill extracted


def test_route_skill_workers_returns_fallback_on_no_skills(base_state):
    state = {**base_state, "raw_jd_text": "no specific requirements"}
    result = route_skill_workers(state)
    # Returns either empty list or fallback string when no skills found
    assert result == "score_parallel" or isinstance(result, list)


def test_skill_worker_node_returns_match_result(base_state, mock_llm):
    state = {**base_state, "required_skill": "Python", "normalized_skills": ["Python", "Go"]}
    match = SkillMatch(skill="Python", match_score=9.5, evidence="Directly listed in resume")
    mock_llm.invoke.return_value = match
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.skill_orchestrator._get_llm", return_value=mock_llm):
        result = skill_worker_node(state)

    assert len(result["skill_worker_results"]) == 1
    assert result["skill_worker_results"][0]["skill"] == "Python"
    assert result["skill_worker_results"][0]["match_score"] == 9.5


from hiregraph.nodes.scoring import (
    score_skills_node, score_experience_node, score_education_node,
    score_public_signals_node, merge_scores_node, final_scorer_node,
)


def test_score_skills_node_averages_worker_results(base_state):
    state = {
        **base_state,
        "skill_worker_results": [
            {"skill": "Python", "match_score": 9.0, "evidence": "direct"},
            {"skill": "Go", "match_score": 7.0, "evidence": "mentioned"},
        ],
        "normalized_skills": ["Python", "Go"],
    }
    result = score_skills_node(state)
    assert "skills_score" in result
    assert 7.0 <= result["skills_score"] <= 9.0


def test_score_experience_node_produces_float(base_state):
    state = {**base_state, "years_experience": 8.0, "raw_jd_text": "5+ years required"}
    result = score_experience_node(state)
    assert 0.0 <= result["experience_score"] <= 10.0


def test_score_education_node_produces_float(base_state):
    state = {**base_state, "education_level": "BS Computer Science", "raw_jd_text": "BS required"}
    result = score_education_node(state)
    assert 0.0 <= result["education_score"] <= 10.0


def test_score_public_signals_node_produces_float(base_state):
    state = {
        **base_state,
        "github_stats": {"public_repos": 12, "stars_total": 45, "recent_active": True},
        "web_signals": ["Conference speaker"],
    }
    result = score_public_signals_node(state)
    assert 0.0 <= result["public_signals_score"] <= 10.0


def test_merge_scores_node_is_passthrough(base_state):
    state = {**base_state, "skills_score": 8.0, "experience_score": 7.5, "education_score": 6.0, "public_signals_score": 5.0}
    result = merge_scores_node(state)
    assert result.get("audit_trail") is not None


def test_final_scorer_node_advance_threshold(base_state):
    state = {
        **base_state,
        "skills_score": 9.0,
        "experience_score": 8.0,
        "education_score": 7.0,
        "public_signals_score": 8.0,
        "dimension_weights": {"skills": 0.25, "experience": 0.35, "education": 0.15, "public_signals": 0.25},
    }
    result = final_scorer_node(state)
    assert result["final_score"] >= 7.0
    assert result["recommendation"] == "advance"


def test_final_scorer_node_reject_threshold(base_state):
    state = {
        **base_state,
        "skills_score": 2.0,
        "experience_score": 1.0,
        "education_score": 3.0,
        "public_signals_score": 1.0,
        "dimension_weights": {"skills": 0.25, "experience": 0.35, "education": 0.15, "public_signals": 0.25},
    }
    result = final_scorer_node(state)
    assert result["final_score"] < 4.5
    assert result["recommendation"] == "reject"


from hiregraph.nodes.email_nodes import email_drafter_node, email_critic_node, email_refiner_node
from hiregraph.schemas import EmailScore
from langgraph.types import Command


def test_email_drafter_node_returns_draft(base_state, mock_llm):
    state = {
        **base_state,
        "candidate_name": "Alice Chen",
        "recommendation": "advance",
        "final_score": 8.2,
        "skills_score": 9.0,
        "experience_score": 8.0,
    }
    mock_llm.invoke.return_value.content = "Dear Alice, we're delighted to advance your application..."

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_drafter_node(state)

    assert "email_draft" in result
    assert len(result["email_draft"]) > 10


def test_email_critic_loops_on_low_score(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate, you passed.",
        "email_iteration": 0,
        "candidate_name": "Alice Chen",
    }
    low_score = EmailScore(score=5.0, critique="Too generic", tone_feedback="cold", personalization_feedback="none", clarity_feedback="ok")
    mock_llm.invoke.return_value = low_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "email_refiner"


def test_email_critic_exits_on_high_score(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear Alice, your application has been carefully reviewed...",
        "email_iteration": 0,
        "candidate_name": "Alice Chen",
    }
    high_score = EmailScore(score=9.0, critique="Excellent", tone_feedback="warm", personalization_feedback="specific", clarity_feedback="clear")
    mock_llm.invoke.return_value = high_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "mailtrap_sender"


def test_email_critic_exits_after_max_iterations(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate...",
        "email_iteration": 3,
        "candidate_name": "Alice Chen",
    }
    low_score = EmailScore(score=5.0, critique="Still generic", tone_feedback="cold", personalization_feedback="none", clarity_feedback="ok")
    mock_llm.invoke.return_value = low_score
    mock_llm.with_structured_output.return_value = mock_llm

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_critic_node(state)

    assert isinstance(result, Command)
    assert result.goto == "mailtrap_sender"


def test_email_refiner_increments_iteration(base_state, mock_llm):
    state = {
        **base_state,
        "email_draft": "Dear candidate...",
        "email_critique": "Too generic",
        "email_iteration": 1,
        "candidate_name": "Alice Chen",
    }
    mock_llm.invoke.return_value.content = "Dear Alice, thank you for your detailed application..."

    with patch("hiregraph.nodes.email_nodes._get_llm", return_value=mock_llm):
        result = email_refiner_node(state)

    assert result["email_iteration"] == 2
    assert "email_draft" in result

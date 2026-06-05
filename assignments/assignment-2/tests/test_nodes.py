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

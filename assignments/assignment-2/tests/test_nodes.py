import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage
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

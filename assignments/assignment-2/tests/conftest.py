import pytest
from unittest.mock import MagicMock


@pytest.fixture
def base_state():
    return {
        "raw_resume_text": "Alice Chen. Senior Backend Engineer. Python, Go, Kubernetes. 8 years experience. BS Computer Science Stanford. github: alicechendev",
        "raw_jd_text": "Senior Backend Engineer. Required: Python, Go, Kubernetes. 5+ years. BS degree.",
        "candidate_name": "",
        "normalized_skills": [],
        "years_experience": 0.0,
        "education_level": "",
        "github_username": None,
        "github_stats": None,
        "web_signals": [],
        "seniority": "mid",
        "dimension_weights": {},
        "skill_worker_results": [],
        "skills_score": 0.0,
        "experience_score": 0.0,
        "education_score": 0.0,
        "public_signals_score": 0.0,
        "final_score": 0.0,
        "recommendation": "borderline",
        "email_draft": "",
        "email_critique": "",
        "email_score": 0.0,
        "email_iteration": 0,
        "error": None,
        "compensation_log": None,
        "audit_trail": [],
        "messages": [],
    }


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke = MagicMock()
    llm.with_structured_output = MagicMock(return_value=llm)
    llm.bind_tools = MagicMock(return_value=llm)
    return llm

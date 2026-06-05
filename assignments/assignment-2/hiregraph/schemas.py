from pydantic import BaseModel, Field
from typing import Literal


class SeniorityClassification(BaseModel):
    seniority: Literal["junior", "mid", "senior", "executive"]
    reasoning: str


class ResumeData(BaseModel):
    candidate_name: str
    raw_skills: list[str]
    education_level: str
    github_username: str | None
    work_history_summary: str


class NormalizedSkills(BaseModel):
    skills: list[str]


class ExperienceData(BaseModel):
    years_experience: float
    most_recent_role: str
    domain_tags: list[str]


class EmailScore(BaseModel):
    score: float = Field(ge=0, le=10)
    critique: str
    tone_feedback: str
    personalization_feedback: str
    clarity_feedback: str


class FinalDecision(BaseModel):
    final_score: float = Field(ge=0, le=10)
    recommendation: Literal["advance", "reject", "borderline"]
    reasoning: str


class SkillMatch(BaseModel):
    skill: str
    match_score: float = Field(ge=0, le=10)
    evidence: str


class ResearchSummary(BaseModel):
    github_username: str | None
    github_public_repos: int
    github_stars_total: int
    github_recent_active: bool
    web_signals: list[str]

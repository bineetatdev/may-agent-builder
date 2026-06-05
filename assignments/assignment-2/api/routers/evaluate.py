from __future__ import annotations
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

router = APIRouter()


class EvaluationResult(BaseModel):
    candidate_name: str
    seniority: str
    skills_score: float
    experience_score: float
    education_score: float
    public_signals_score: float
    final_score: float
    recommendation: str
    email_draft: str
    audit_trail: list[dict]


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate(
    resume: UploadFile = File(...),
    jd_text: str = Form(...),
):
    from hiregraph.graph import compile_graph

    content = await resume.read()
    if resume.filename and resume.filename.endswith(".pdf"):
        import fitz
        doc = fitz.open(stream=content, filetype="pdf")
        resume_text = "\n".join(page.get_text() for page in doc)
    else:
        resume_text = content.decode("utf-8", errors="replace")

    graph = compile_graph()
    initial = {
        "raw_resume_text": resume_text,
        "raw_jd_text": jd_text,
        "candidate_name": "", "normalized_skills": [], "years_experience": 0.0,
        "education_level": "", "github_username": None, "github_stats": None,
        "web_signals": [], "seniority": "mid", "dimension_weights": {},
        "skill_worker_results": [], "skills_score": 0.0, "experience_score": 0.0,
        "education_score": 0.0, "public_signals_score": 0.0, "final_score": 0.0,
        "recommendation": "borderline", "email_draft": "", "email_critique": "",
        "email_score": 0.0, "email_iteration": 0, "error": None,
        "compensation_log": None, "audit_trail": [], "messages": [],
    }

    try:
        result = graph.invoke(initial)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return EvaluationResult(
        candidate_name=result.get("candidate_name", ""),
        seniority=result.get("seniority", "mid"),
        skills_score=result.get("skills_score", 0.0),
        experience_score=result.get("experience_score", 0.0),
        education_score=result.get("education_score", 0.0),
        public_signals_score=result.get("public_signals_score", 0.0),
        final_score=result.get("final_score", 0.0),
        recommendation=result.get("recommendation", "borderline"),
        email_draft=result.get("email_draft", ""),
        audit_trail=result.get("audit_trail", []),
    )


@router.get("/graph")
async def get_graph_png():
    path = Path("graph.png")
    if not path.exists():
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
    if not path.exists():
        raise HTTPException(status_code=503, detail="Graph PNG not available")
    return FileResponse("graph.png", media_type="image/png")


@router.get("/health")
async def health():
    return {"status": "ok"}

#!/usr/bin/env python3
"""HireGraph CLI — run resume screening scenarios and print scoreboard."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()

console = Console()

SCENARIOS = [
    ("sample_data/resume_strong.txt",     "sample_data/jd_backend_senior.md", "Alice Chen (strong)"),
    ("sample_data/resume_borderline.txt", "sample_data/jd_backend_senior.md", "Bob Martinez (borderline)"),
    ("sample_data/resume_weak.txt",       "sample_data/jd_backend_senior.md", "Carol Kim (weak)"),
]


def read_file(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        import fitz
        doc = fitz.open(str(p))
        return "\n".join(page.get_text() for page in doc)
    return p.read_text(encoding="utf-8")


def _make_initial_state(resume_text: str, jd_text: str) -> dict:
    return {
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


def run_scenario(resume_path: str, jd_path: str, label: str) -> dict:
    from hiregraph.graph import compile_graph
    graph = compile_graph()
    console.print(f"\n[bold cyan]Running:[/bold cyan] {label}")
    result = graph.invoke(_make_initial_state(read_file(resume_path), read_file(jd_path)))
    return result


def print_scoreboard(results: list[dict]) -> None:
    table = Table(title="HireGraph Scoreboard", show_header=True, header_style="bold magenta")
    table.add_column("Candidate", style="cyan")
    table.add_column("Seniority")
    table.add_column("Score", justify="right")
    table.add_column("Recommendation", justify="center")
    for r in results:
        rec = r.get("recommendation", "?")
        color = {"advance": "green", "reject": "red", "borderline": "yellow"}.get(rec, "white")
        table.add_row(
            r.get("candidate_name", "?"),
            r.get("seniority", "?"),
            str(r.get("final_score", 0.0)),
            f"[{color}]{rec}[/{color}]",
        )
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="HireGraph resume screener")
    parser.add_argument("--resume", help="Path to resume file (PDF or TXT)")
    parser.add_argument("--jd", help="Path to job description file")
    parser.add_argument("--mocks", action="store_true", help="Use mock external APIs")
    parser.add_argument("--export-graph", action="store_true", help="Export graph PNG and exit")
    args = parser.parse_args()

    if args.mocks:
        os.environ["MOCKS"] = "true"

    if args.export_graph:
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
        return

    if args.resume and args.jd:
        result = run_scenario(args.resume, args.jd, Path(args.resume).stem)
        print_scoreboard([result])
    else:
        from hiregraph.graph import export_graph_png
        export_graph_png("graph.png")
        results = []
        for resume, jd, label in SCENARIOS:
            r = run_scenario(resume, jd, label)
            results.append(r)
        print_scoreboard(results)


if __name__ == "__main__":
    main()

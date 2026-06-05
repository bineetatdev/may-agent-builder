from __future__ import annotations

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import RetryPolicy, Send
import httpx

from hiregraph.state import HireGraphState
from hiregraph.nodes.parse_chain import ingest_node, parse_chain_node, parse_corrector_node
from hiregraph.nodes.classify import (
    classify_seniority_node, junior_weights_node, mid_weights_node,
    senior_weights_node, executive_weights_node,
)
from hiregraph.nodes.research_agent import research_agent_node, extract_research_node, RESEARCH_TOOLS
from hiregraph.nodes.skill_orchestrator import route_skill_workers, skill_worker_node
from hiregraph.nodes.scoring import (
    score_skills_node, score_experience_node, score_education_node,
    score_public_signals_node, merge_scores_node, final_scorer_node,
)
from hiregraph.nodes.email_nodes import (
    email_drafter_node, email_critic_node, email_refiner_node, mailtrap_sender_node,
    EMAIL_DRAFTER_RETRY,
)
from hiregraph.nodes.logger_node import logger_node
from hiregraph.nodes.compensation import compensation_node

RESEARCH_RETRY = RetryPolicy(max_attempts=3, retry_on=(httpx.TimeoutException, httpx.HTTPStatusError, Exception))


def _route_to_scorers(state: HireGraphState) -> list[Send]:
    return [
        Send("score_skills", state),
        Send("score_experience", state),
        Send("score_education", state),
        Send("score_public_signals", state),
    ]


def compile_graph():
    builder = StateGraph(HireGraphState)

    # --- Add nodes ---
    builder.add_node("ingest", ingest_node)
    builder.add_node("parse_chain", parse_chain_node)
    builder.add_node("parse_corrector", parse_corrector_node)
    builder.add_node("classify_seniority", classify_seniority_node)
    builder.add_node("junior_weights", junior_weights_node)
    builder.add_node("mid_weights", mid_weights_node)
    builder.add_node("senior_weights", senior_weights_node)
    builder.add_node("executive_weights", executive_weights_node)
    builder.add_node("research_agent", research_agent_node, retry_policy=RESEARCH_RETRY)
    builder.add_node("research_tools", ToolNode(RESEARCH_TOOLS))
    builder.add_node("extract_research", extract_research_node)
    builder.add_node("skill_orchestrator", lambda s: {})
    builder.add_node("skill_worker", skill_worker_node)
    builder.add_node("score_parallel", lambda s: {})
    builder.add_node("score_skills", score_skills_node)
    builder.add_node("score_experience", score_experience_node)
    builder.add_node("score_education", score_education_node)
    builder.add_node("score_public_signals", score_public_signals_node)
    builder.add_node("merge_scores", merge_scores_node)
    builder.add_node("final_scorer", final_scorer_node)
    builder.add_node("email_drafter", email_drafter_node, retry_policy=EMAIL_DRAFTER_RETRY)
    builder.add_node("email_critic", email_critic_node)
    builder.add_node("email_refiner", email_refiner_node)
    builder.add_node("mailtrap_sender", mailtrap_sender_node)
    builder.add_node("logger", logger_node)
    builder.add_node("compensation", compensation_node)

    # --- Sequential edges ---
    builder.set_entry_point("ingest")
    builder.add_edge("ingest", "parse_chain")
    builder.add_edge("parse_chain", "classify_seniority")
    # parse_chain returns Command — routes itself to parse_corrector or classify_seniority
    builder.add_edge("parse_corrector", "parse_chain")

    # classify_seniority returns Command to one of 4 weight nodes
    # Each weight node returns dict — needs explicit edges to research_agent
    builder.add_edge("junior_weights", "research_agent")
    builder.add_edge("mid_weights", "research_agent")
    builder.add_edge("senior_weights", "research_agent")
    builder.add_edge("executive_weights", "research_agent")

    # Research agent tool loop
    builder.add_conditional_edges(
        "research_agent",
        tools_condition,
        {"tools": "research_tools", END: "extract_research"},
    )
    builder.add_edge("research_tools", "research_agent")
    builder.add_edge("extract_research", "skill_orchestrator")

    # Skill orchestrator fan-out via conditional edge
    builder.add_conditional_edges(
        "skill_orchestrator",
        route_skill_workers,
        ["skill_worker", "score_parallel"],
    )
    builder.add_edge("skill_worker", "score_parallel")

    # Parallel scoring fan-out
    builder.add_conditional_edges(
        "score_parallel",
        _route_to_scorers,
        ["score_skills", "score_experience", "score_education", "score_public_signals"],
    )
    builder.add_edge("score_skills", "merge_scores")
    builder.add_edge("score_experience", "merge_scores")
    builder.add_edge("score_education", "merge_scores")
    builder.add_edge("score_public_signals", "merge_scores")
    builder.add_edge("merge_scores", "final_scorer")
    builder.add_edge("final_scorer", "email_drafter")

    # Email critic loop — email_critic returns Command to email_refiner or mailtrap_sender
    builder.add_edge("email_drafter", "email_critic")
    builder.add_edge("email_refiner", "email_critic")
    builder.add_edge("mailtrap_sender", "logger")
    builder.add_edge("logger", END)
    builder.add_edge("compensation", "logger")

    return builder.compile()


def export_graph_png(path: str = "graph.png") -> None:
    graph = compile_graph()
    try:
        png_bytes = graph.get_graph(xray=True).draw_mermaid_png()
        with open(path, "wb") as f:
            f.write(png_bytes)
        print(f"Graph saved to {path}")
    except Exception as exc:
        print(f"Could not export graph PNG (requires internet for mermaid.ink): {exc}")

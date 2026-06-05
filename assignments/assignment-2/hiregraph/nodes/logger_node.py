from __future__ import annotations
import json
import time
from datetime import datetime, timezone

from hiregraph.state import HireGraphState, AuditEntry


def _audit(node: str, verdict: str, start: float) -> AuditEntry:
    return {
        "node": node,
        "verdict": verdict,
        "duration_ms": round((time.time() - start) * 1000, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def logger_node(state: HireGraphState) -> dict:
    start = time.time()
    summary = {
        "candidate": state.get("candidate_name"),
        "seniority": state.get("seniority"),
        "final_score": state.get("final_score"),
        "recommendation": state.get("recommendation"),
        "email_iterations": state.get("email_iteration"),
        "audit_nodes": [e["node"] for e in state.get("audit_trail", [])],
    }
    print(f"\n[HireGraph] Decision logged: {json.dumps(summary, indent=2)}")
    return {"audit_trail": [_audit("logger", "logged", start)]}

from __future__ import annotations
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


def compensation_node(state: HireGraphState) -> dict:
    """Saga compensation: logs failure, sets safe default, routes to clean terminal state."""
    start = time.time()
    error = state.get("error", "unknown error")
    log = f"Compensation triggered after: {error}"
    print(f"\n[HireGraph COMPENSATION] {log}")
    return {
        "recommendation": "borderline",
        "final_score": state.get("final_score", 0.0),
        "compensation_log": log,
        "error": None,
        "audit_trail": [_audit("compensation", log, start)],
    }

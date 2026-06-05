import os
import httpx


def send_candidate_email(to_email: str, candidate_name: str, body: str) -> dict:
    """Send email via Mailtrap sandbox. Returns delivery status dict."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return {"status": "sent_mock", "to": to_email, "message_id": "mock-001"}
    api_key = os.environ["MAILTRAP_API_KEY"]
    inbox_id = os.environ["MAILTRAP_INBOX_ID"]
    payload = {
        "to": [{"email": to_email, "name": candidate_name}],
        "from": {"email": "recruiter@hiregraph.io", "name": "HireGraph Recruiter"},
        "subject": f"Your application status — {candidate_name}",
        "text": body,
    }
    try:
        resp = httpx.post(
            f"https://sandbox.api.mailtrap.io/api/send/{inbox_id}",
            json=payload,
            headers={"Api-Token": api_key},
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as exc:
        return {"status": "error", "to": to_email, "error": str(exc)}

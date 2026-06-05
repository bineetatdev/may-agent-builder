import os
import httpx
from langchain_core.tools import tool


def _github_headers() -> dict:
    token = os.getenv("GITHUB_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.v3+json"}
    return {"Accept": "application/vnd.github.v3+json"}


@tool
def github_profile_lookup(username: str) -> str:
    """Look up a GitHub user profile and return public stats."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return f'{{"login": "{username}", "public_repos": 12, "followers": 45, "bio": "Software Engineer"}}'
    resp = httpx.get(f"https://api.github.com/users/{username}", headers=_github_headers(), timeout=10.0)
    if resp.status_code == 404:
        return f"GitHub user '{username}' not found."
    resp.raise_for_status()
    data = resp.json()
    return str({"login": data.get("login"), "public_repos": data.get("public_repos"), "followers": data.get("followers"), "bio": data.get("bio")})


@tool
def github_repo_stats(username: str) -> str:
    """Get top repositories and star counts for a GitHub user."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return '[{"name": "mock-project", "stargazers_count": 23, "language": "Python"}]'
    resp = httpx.get(
        f"https://api.github.com/users/{username}/repos",
        headers=_github_headers(),
        params={"sort": "stars", "per_page": 5},
        timeout=10.0,
    )
    if resp.status_code == 404:
        return f"No repositories found for GitHub user '{username}'."
    resp.raise_for_status()
    repos = resp.json()
    return str([{"name": r.get("name", "unknown"), "stargazers_count": r.get("stargazers_count", 0), "language": r.get("language", "Unknown")} for r in repos])

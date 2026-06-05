import os
from langchain_core.tools import tool


@tool
def tavily_search(query: str) -> str:
    """Search the web for information about a candidate or topic."""
    if os.getenv("MOCKS", "false").lower() == "true":
        return f"[MOCK] Web search results for '{query}': No notable public presence found."
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    result = client.search(query=query, max_results=3)
    snippets = [r.get("content", "") for r in result.get("results", [])]
    return "\n".join(snippets) if snippets else "No results found."

from ddgs import DDGS
from urllib.parse import urlparse


def search_web(query, max_results=6):
    """
    Search the web and return a compact list of source leads.
    Search snippets are not full-page verification.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty search query is required.")

    try:
        # Avoid DDGS' `auto` mode: it may choose a slow/unavailable engine
        # (observed: Mojeek timed out before returning any results). Use a
        # bounded race across maintained providers instead.
        with DDGS(timeout=8) as ddgs:
            raw_results = list(ddgs.text(
                query.strip(),
                max_results=max_results,
                backend="duckduckgo,brave,yahoo",
            ))

        if not raw_results:
            return {
                "query": query,
                "results": [],
                "error": (
                    "The configured search providers returned no results. "
                    "They may be unreachable because of internet, firewall, "
                    "proxy, or certificate-store settings."
                ),
                "note": "Search did not produce usable results. Do not invent facts.",
            }

        results = []
        for item in raw_results:
            url = item.get("href") or item.get("url")
            if not url:
                continue

            parsed_url = urlparse(url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
                continue

            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("body", ""),
                "url": url,
            })

        return {
            "query": query,
            "results": results,
            "evidence_level": "search_snippet_only",
            "note": (
                "These are search-result snippets, not full-page verification. "
                "Do not claim to have read the page or verified a publication date. "
                "Only use a result when its title and snippet directly support "
                "the criterion; state when the evidence is limited."
            ),
        }

    except Exception as error:
        return {
            "query": query,
            "results": [],
            "error": str(error),
            "note": "Search failed. Do not invent facts or substitute assumptions.",
        }

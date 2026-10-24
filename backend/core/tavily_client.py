"""
RakshAI Cloud Core - Tavily Grounding Client
Searches verified industrial safety and engineering standards (OSHA, ASME, API).
"""

import logging
from typing import Any

from tavily import AsyncTavilyClient

from backend.core.config import settings

logger = logging.getLogger("RakshAI.TavilyClient")


class ComplianceGrounder:
    """
    Executes focused engineering lookups to retrieve industry safety codes.
    """

    def __init__(self):
        if settings.TAVILY_API_KEY:
            self.client = AsyncTavilyClient(api_key=settings.TAVILY_API_KEY)
            self.is_active = True
        else:
            self.client = None
            self.is_active = False
            logger.warning(
                "Tavily API key not found. External regulatory grounding will be bypassed"
            )

    async def search_standards(
        self, query: str, domains: list[str] | None = None, max_results: int = 3
    ) -> list[dict[str, Any]]:
        """
        Executes a targeted search restricted to trusted industrial regulatory domains.
        """
        if not self.is_active or not self.client:
            return []

        target_domains = domains or [
            "osha.gov",
            "api.org",
            "asme.org",
            "nfpa.org",
            "chemicalprocessing.com",
        ]

        try:
            logger.info(f"Grounding query via Tavily: {query}")
            response = await self.client.search(
                query=f"industrial safety standard regulation: {query}",
                search_depth="advanced",
                include_domains=target_domains,
                max_results=max_results,
            )
            results = []
            for item in response.get("results", []):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "snippet": item.get("content", ""),
                        "score": item.get("score", 0.0),
                    }
                )
            return results
        except Exception as e:
            logger.error(f"Error querying Tavily standards API: {e!s}")
            return []


compliance_grounder = ComplianceGrounder()

"""
DeepRare Live Interface.

HTTP client for connecting to the DeepRare sidecar service.
Parses raw NL output into structured differential with reasoning.
"""

import asyncio
import logging

import httpx
from typing import List, Dict, Optional

from .deeprare_parser import parse_deeprare_output, normalize_confidence
from .disease_resolver import DiseaseNameResolver

logger = logging.getLogger(__name__)


class DeepRareLive:
    """
    Live HTTP client for the DeepRare sidecar.

    Calls the sidecar's /api/diagnose endpoint, parses the raw NL output
    into a structured differential, and resolves disease names to IDs.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8090",
        timeout: float = 180.0,
        api_key: Optional[str] = None,
        disease_resolver: Optional[DiseaseNameResolver] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key
        self.disease_resolver = disease_resolver

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 5,
    ) -> Dict:
        """
        Call the DeepRare sidecar and parse the result.

        Retries once on transient failure with 5s backoff.
        """
        payload = {"hpo_terms": observed_phenotypes, "top_k": top_k}
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        f"{self.base_url}/api/diagnose",
                        json=payload,
                        headers=headers,
                    )
                    response.raise_for_status()
                    data = response.json()

                raw_result = data.get("result", data)
                parsed = parse_deeprare_output(raw_result)
                diseases = normalize_confidence(parsed["diseases"])

                if self.disease_resolver:
                    self.disease_resolver.resolve_all(diseases)

                differential = [
                    {
                        "disease_id": d.get("disease_id", f"UNRESOLVED:{d['name']}"),
                        "disease_name": d["name"],
                        "confidence": d["confidence"],
                        "reasoning": d.get("reasoning", ""),
                    }
                    for d in diseases
                ]

                raw_reasoning = {
                    d["name"]: d.get("reasoning", "")
                    for d in diseases
                    if d.get("reasoning")
                }

                return {
                    "differential": differential,
                    "source": "deeprare_live",
                    "raw_reasoning": raw_reasoning,
                    "raw_text": parsed.get("raw_text", ""),
                    "n_input_phenotypes": len(observed_phenotypes),
                }

            except (httpx.HTTPError, Exception) as e:
                last_error = e
                logger.warning(
                    "DeepRare sidecar attempt %d failed: %s", attempt + 1, e
                )
                if attempt == 0:
                    await asyncio.sleep(5)

        return {
            "differential": [],
            "source": "deeprare_live",
            "error": str(last_error),
            "raw_reasoning": {},
            "n_input_phenotypes": len(observed_phenotypes),
        }

    async def health_check(self) -> bool:
        """Check if DeepRare sidecar is accessible."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/health")
                return response.status_code == 200
        except httpx.HTTPError:
            return False

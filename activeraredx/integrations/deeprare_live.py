"""
DeepRare Live Interface (Stretch Goal).

HTTP client for connecting to a live DeepRare API endpoint.
"""

import httpx
from typing import List, Dict, Optional


class DeepRareLive:
    """
    Live HTTP client for DeepRare API.

    Stretch goal — the mock interface is the primary path.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        timeout: float = 30.0,
        api_key: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 10,
    ) -> Dict:
        """
        Call the live DeepRare API.

        Expected DeepRare endpoint:
            POST /api/diagnose
            Body: {"hpo_terms": ["HP:...", ...], "top_k": 10}
            Response: {"differential": [...]}
        """
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "hpo_terms": observed_phenotypes,
            "top_k": top_k,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/diagnose",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()

                differential = data.get("differential", [])
                standardized = []
                for entry in differential:
                    standardized.append({
                        "disease_id": entry.get("disease_id", entry.get("omim_id", "")),
                        "disease_name": entry.get(
                            "disease_name", entry.get("name", "")
                        ),
                        "confidence": float(
                            entry.get("confidence", entry.get("score", 0))
                        ),
                    })

                return {
                    "differential": standardized,
                    "source": "deeprare_live",
                    "n_input_phenotypes": len(observed_phenotypes),
                }

        except httpx.HTTPError as e:
            return {
                "differential": [],
                "source": "deeprare_live",
                "error": str(e),
                "n_input_phenotypes": len(observed_phenotypes),
            }

    async def health_check(self) -> bool:
        """Check if DeepRare API is accessible."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/health")
                return response.status_code == 200
        except httpx.HTTPError:
            return False

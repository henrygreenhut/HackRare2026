"""
DeepRare Unified Interface.

Provides a single interface that routes to mock or live DeepRare
with automatic fallback.
"""

from typing import List, Dict, Optional

from .deeprare_mock import DeepRareMock
from .deeprare_live import DeepRareLive


class DeepRareInterface:
    """
    Unified interface for DeepRare with automatic fallback.

    Tries live API first (if configured), falls back to mock.
    """

    def __init__(
        self,
        mock_path: Optional[str] = None,
        hpoa_path: Optional[str] = None,
        live_url: Optional[str] = None,
        api_key: Optional[str] = None,
        resolver=None,
    ):
        self.mock = DeepRareMock(
            resolver=resolver,
            hpoa_path=hpoa_path,
            rarebench_path=mock_path,
        )

        self.live = None
        if live_url:
            self.live = DeepRareLive(base_url=live_url, api_key=api_key)

        self.use_live = live_url is not None

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 10,
        force_mock: bool = False,
    ) -> Dict:
        """
        Get differential diagnosis, with automatic fallback.

        Tries live DeepRare first if configured and not force_mock,
        falls back to mock on failure.
        """
        if self.use_live and not force_mock and self.live:
            try:
                result = await self.live.diagnose(observed_phenotypes, top_k)
                if result.get("differential") and not result.get("error"):
                    return result
            except Exception:
                pass

        return await self.mock.diagnose(observed_phenotypes, top_k)

    async def is_live_available(self) -> bool:
        """Check if live DeepRare API is accessible."""
        if self.live:
            return await self.live.health_check()
        return False

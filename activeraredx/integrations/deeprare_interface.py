"""
DeepRare Unified Interface.

Provides a single interface that routes to mock or live DeepRare
with automatic fallback. Priority: live API > GNN cosine mock > Jaccard mock.
"""

import torch
from pathlib import Path
from typing import List, Dict, Optional

from .deeprare_mock import DeepRareMock, DeepRareRealisticMock
from .deeprare_live import DeepRareLive
from .disease_resolver import DiseaseNameResolver


class DeepRareInterface:
    """
    Unified interface for DeepRare with automatic fallback.

    Priority: live API > GNN cosine mock > Jaccard mock.
    The GNN cosine mock is used when disease_embeddings.pt exists,
    providing more realistic neural-like disease rankings.
    """

    def __init__(
        self,
        mock_path: Optional[str] = None,
        hpoa_path: Optional[str] = None,
        live_url: Optional[str] = None,
        api_key: Optional[str] = None,
        resolver=None,
        checkpoint_dir: Optional[str] = None,
    ):
        self.jaccard_mock = DeepRareMock(
            resolver=resolver,
            hpoa_path=hpoa_path,
            rarebench_path=mock_path,
        )

        self.gnn_mock = None
        if checkpoint_dir:
            self._try_load_gnn_mock(checkpoint_dir, resolver)

        # Build disease name resolver for live mode
        disease_resolver = DiseaseNameResolver(resolver) if resolver else None

        self.live = None
        if live_url:
            self.live = DeepRareLive(
                base_url=live_url,
                api_key=api_key,
                disease_resolver=disease_resolver,
            )

        self.use_live = live_url is not None

    def _try_load_gnn_mock(self, checkpoint_dir: str, resolver=None):
        """Load GNN cosine mock if trained embeddings are available."""
        ckpt_path = Path(checkpoint_dir)
        disease_emb_path = ckpt_path / "disease_embeddings.pt"
        pheno_emb_path = ckpt_path / "phenotype_embeddings.pt"

        if not disease_emb_path.exists() or not pheno_emb_path.exists():
            return
        if resolver is None:
            return

        try:
            disease_emb = torch.load(str(disease_emb_path), map_location="cpu", weights_only=True)
            pheno_emb = torch.load(str(pheno_emb_path), map_location="cpu", weights_only=True)

            disease_ids = [
                resolver.idx_to_disease.get(i, f"disease_{i}")
                for i in range(disease_emb.shape[0])
            ]

            self.gnn_mock = DeepRareRealisticMock(
                disease_embeddings=disease_emb,
                phenotype_embeddings=pheno_emb,
                disease_ids=disease_ids,
                phenotype_to_idx=resolver.phenotype_to_idx,
            )
        except Exception:
            self.gnn_mock = None

    @property
    def mock_type(self) -> str:
        if self.gnn_mock is not None:
            return "gnn_cosine"
        return "jaccard"

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 10,
        force_mock: bool = False,
    ) -> Dict:
        """
        Get differential diagnosis with automatic fallback.

        Priority: live API > GNN cosine mock > Jaccard mock.
        Live results include raw_reasoning from the DeepRare sidecar.
        """
        if self.use_live and not force_mock and self.live:
            try:
                result = await self.live.diagnose(observed_phenotypes, top_k)
                if result.get("differential") and not result.get("error"):
                    return result
            except Exception:
                pass

        if self.gnn_mock is not None:
            try:
                result = await self.gnn_mock.diagnose(observed_phenotypes, top_k)
                if result.get("differential"):
                    result["raw_reasoning"] = {}
                    return result
            except Exception:
                pass

        mock_result = await self.jaccard_mock.diagnose(observed_phenotypes, top_k)
        mock_result["raw_reasoning"] = {}
        return mock_result

    async def is_live_available(self) -> bool:
        """Check if live DeepRare API is accessible."""
        if self.live:
            return await self.live.health_check()
        return False

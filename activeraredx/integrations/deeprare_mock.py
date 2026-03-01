"""
DeepRare Mock Interface.

Simulates DeepRare's diagnostic output. Two implementations:
- DeepRareMock: Jaccard similarity on HPOA (always available)
- DeepRareRealisticMock: GNN cosine similarity (requires trained embeddings)
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Set
from pathlib import Path

from activeraredx.modules.phenotype_resolver import PhenotypeProfileResolver


class DeepRareMock:
    """
    Mock DeepRare using Jaccard similarity between patient phenotypes
    and disease phenotype profiles from HPOA.
    """

    def __init__(
        self,
        resolver: Optional[PhenotypeProfileResolver] = None,
        hpoa_path: Optional[str] = None,
        rarebench_path: Optional[str] = None,
    ):
        if resolver:
            self.resolver = resolver
        elif hpoa_path:
            self.resolver = PhenotypeProfileResolver(hpoa_path)
        else:
            self.resolver = None

        self.rarebench_cases = {}
        if rarebench_path and Path(rarebench_path).exists():
            self._load_rarebench(rarebench_path)

    def _load_rarebench(self, path: str):
        """Load RareBench cases for lookup-based mock."""
        rb_dir = Path(path)
        for json_file in rb_dir.glob("*.json"):
            try:
                with open(json_file) as f:
                    cases = json.load(f)
                for case in cases:
                    case_id = case.get("id", case.get("patient_id", ""))
                    if case_id:
                        self.rarebench_cases[case_id] = case
            except (json.JSONDecodeError, KeyError):
                pass

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 10,
    ) -> Dict:
        """
        Generate a mock differential diagnosis.

        Uses Jaccard similarity: |observed ∩ disease_phenotypes| / |observed ∪ disease_phenotypes|
        """
        if not self.resolver:
            return self._fallback_diagnosis(observed_phenotypes)

        observed_set = set(observed_phenotypes)
        scores = []

        for disease_id, phenotype_profile in self.resolver.disease_phenotype_map.items():
            disease_phenotypes = set(phenotype_profile.keys())
            if not disease_phenotypes:
                continue

            intersection = len(observed_set & disease_phenotypes)
            union = len(observed_set | disease_phenotypes)
            jaccard = intersection / union if union > 0 else 0

            weighted_score = sum(
                phenotype_profile.get(hpo, 0) for hpo in observed_set & disease_phenotypes
            )

            combined = 0.5 * jaccard + 0.5 * (
                weighted_score / max(len(observed_set), 1)
            )

            scores.append({
                "disease_id": disease_id,
                "disease_name": disease_id,
                "confidence": combined,
                "jaccard_similarity": jaccard,
                "matching_phenotypes": sorted(observed_set & disease_phenotypes),
                "n_matching": intersection,
            })

        scores.sort(key=lambda x: x["confidence"], reverse=True)
        differential = scores[:top_k]

        total_conf = sum(d["confidence"] for d in differential)
        if total_conf > 0:
            for d in differential:
                d["confidence"] /= total_conf

        return {
            "differential": differential,
            "source": "mock_jaccard",
            "n_input_phenotypes": len(observed_phenotypes),
        }

    def _fallback_diagnosis(self, observed_phenotypes: List[str]) -> Dict:
        """Fallback when no resolver is available."""
        return {
            "differential": [
                {
                    "disease_id": f"OMIM:MOCK_{i}",
                    "disease_name": f"Mock Disease {i}",
                    "confidence": 1.0 / (i + 1),
                    "matching_phenotypes": observed_phenotypes[:2],
                }
                for i in range(5)
            ],
            "source": "mock_fallback",
            "n_input_phenotypes": len(observed_phenotypes),
        }


class DeepRareRealisticMock:
    """
    Neural mock that produces DeepRare-shaped output using GNN embeddings.

    Uses negative L2 (Euclidean) distance between the mean-pooled patient
    phenotype embeddings and all disease node embeddings from the trained
    GNN. This matches the triplet margin loss (Euclidean) used during GNN
    training, preserving the magnitude information the model learned.
    """

    def __init__(
        self,
        disease_embeddings: torch.Tensor,
        phenotype_embeddings: torch.Tensor,
        disease_ids: List[str],
        phenotype_to_idx: Dict[str, int],
        temperature: float = 0.1,
    ):
        self.disease_embeddings = disease_embeddings.float()
        self.phenotype_embeddings = phenotype_embeddings
        self.disease_ids = disease_ids
        self.phenotype_to_idx = phenotype_to_idx
        self.temperature = temperature

    async def diagnose(
        self,
        observed_phenotypes: List[str],
        top_k: int = 10,
    ) -> Dict:
        """Generate a differential via negative L2 distance in GNN embedding space."""
        obs_indices = [
            self.phenotype_to_idx[p]
            for p in observed_phenotypes
            if p in self.phenotype_to_idx
        ]

        if not obs_indices:
            return {
                "differential": [],
                "source": "mock_gnn_l2",
                "n_input_phenotypes": len(observed_phenotypes),
            }

        patient_emb = self.phenotype_embeddings[obs_indices].float().mean(dim=0)

        # Negative L2 distance: closer diseases get higher scores
        dists = torch.cdist(patient_emb.unsqueeze(0), self.disease_embeddings).squeeze(0)
        neg_dists = -dists
        scores = torch.softmax(neg_dists / self.temperature, dim=0).cpu().numpy()

        top_indices = np.argsort(-scores)[:top_k]
        differential = [
            {
                "disease_id": self.disease_ids[i],
                "disease_name": self.disease_ids[i],
                "confidence": float(scores[i]),
                "rank": rank + 1,
            }
            for rank, i in enumerate(top_indices)
        ]

        total_conf = sum(d["confidence"] for d in differential)
        if total_conf > 0:
            for d in differential:
                d["confidence"] /= total_conf

        return {
            "differential": differential,
            "source": "mock_gnn_l2",
            "n_input_phenotypes": len(observed_phenotypes),
        }

"""
DeepRare Mock Interface.

Simulates DeepRare's diagnostic output using Jaccard similarity on
the HPOA database. Primary path for development and hackathon demo.
"""

import json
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

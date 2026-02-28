"""
"What Would Change My Mind" (WWCMM) Generator.

For each disease in the differential, generates supporting evidence,
contradicting evidence, and decisive phenotypes that would shift the
diagnosis. Enhanced with VAE phenotype decoder for imputation-based reasoning.
"""

import torch
from typing import Dict, List, Optional, Set


class WhatWouldChangeMindGenerator:
    """
    For each disease in the differential, generate:
        - Supporting: observed phenotypes matching this disease
        - Contradicting: observed phenotypes unexpected for this disease
        - Decisive if found: phenotypes with high P(present | disease) from VAE
          but low P(present | other diseases)
        - Decisive if absent: phenotypes whose absence would strongly support

    Uses VAE phenotype decoder probabilities instead of raw HPOA frequencies.
    The VAE accounts for which phenotypes are ALREADY observed, so its
    predictions are conditional on the current evidence.
    """

    def __init__(self, partial_vae=None, phenotype_resolver=None):
        self.vae = partial_vae
        self.resolver = phenotype_resolver

    def generate(
        self,
        differential: list,
        observed_phenotypes: list,
        vae_phenotype_probs: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Generate WWCMM report for each disease in differential.

        Args:
            differential: list of dicts with disease_id, confidence, etc.
            observed_phenotypes: list of observed HPO IDs
            vae_phenotype_probs: (n_phenotypes,) from VAE decoder
        """
        report = {}
        observed_set = set(observed_phenotypes)

        for disease in differential:
            disease_id = disease["disease_id"]

            if self.resolver:
                profile = self.resolver.get_profile(disease_id)
            else:
                profile = {}

            supporting = []
            contradicting = []
            decisive_if_found = []
            decisive_if_absent = []

            for hpo_id, expected_freq in profile.items():
                if hpo_id in observed_set:
                    if expected_freq > 0.1:
                        entry = {
                            "hpo_id": hpo_id,
                            "hpo_name": self._get_name(hpo_id),
                            "expected_frequency": expected_freq,
                        }
                        supporting.append(entry)
                    elif expected_freq < 0.05:
                        entry = {
                            "hpo_id": hpo_id,
                            "hpo_name": self._get_name(hpo_id),
                            "expected_frequency": expected_freq,
                            "note": "Observed but unexpected for this disease",
                        }
                        contradicting.append(entry)
                else:
                    vae_prob = 0.5
                    if (
                        vae_phenotype_probs is not None
                        and self.resolver
                        and hpo_id in self.resolver.phenotype_to_idx
                    ):
                        pheno_idx = self.resolver.phenotype_to_idx[hpo_id]
                        if pheno_idx < len(vae_phenotype_probs):
                            vae_prob = float(vae_phenotype_probs[pheno_idx])

                    if expected_freq > 0.7 and vae_prob > 0.5:
                        decisive_if_found.append({
                            "hpo_id": hpo_id,
                            "hpo_name": self._get_name(hpo_id),
                            "expected_frequency": expected_freq,
                            "vae_predicted_probability": round(vae_prob, 3),
                        })
                    elif expected_freq > 0.7 and vae_prob < 0.3:
                        decisive_if_absent.append({
                            "hpo_id": hpo_id,
                            "hpo_name": self._get_name(hpo_id),
                            "expected_frequency": expected_freq,
                            "vae_predicted_probability": round(vae_prob, 3),
                            "note": (
                                "Disease expects this phenotype, but VAE predicts "
                                "unlikely given current evidence"
                            ),
                        })

            report[disease_id] = {
                "disease_id": disease_id,
                "disease_name": disease.get("disease_name", disease_id),
                "confidence": disease.get("confidence", 0),
                "supporting": sorted(
                    supporting, key=lambda x: x["expected_frequency"], reverse=True
                )[:10],
                "contradicting": contradicting[:5],
                "decisive_if_found": sorted(
                    decisive_if_found,
                    key=lambda x: x.get("vae_predicted_probability", 0),
                    reverse=True,
                )[:5],
                "decisive_if_absent": decisive_if_absent[:5],
            }

        return report

    def _get_name(self, hpo_id: str) -> str:
        if self.resolver:
            return self.resolver.get_name(hpo_id)
        return hpo_id

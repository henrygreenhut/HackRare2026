"""
Dual Information Gain Engine.

Combines VAE-based (learned, captures correlations) and Bayesian
frequency-based (interpretable, doesn't require training) information
gain. The final recommendation blends both.
"""

import torch
from typing import Dict, Set

from .partial_vae import PartialVAE
from .bayesian_ig import BayesianInformationGainEngine


class DualInformationGainEngine:
    """
    Blends VAE-based and Bayesian information gain.

    IG_combined(j) = alpha * IG_vae(j) + (1-alpha) * IG_bayesian(j)

    VAE captures phenotype correlations but may be miscalibrated on rare
    diseases with few training examples. Bayesian is perfectly calibrated to
    HPOA frequencies but assumes phenotype independence. Blending gets the
    best of both.
    """

    def __init__(
        self,
        partial_vae: PartialVAE,
        bayesian_engine: BayesianInformationGainEngine,
        alpha: float = 0.6,
    ):
        self.vae = partial_vae
        self.bayesian = bayesian_engine
        self.alpha = alpha

    def rank_acquisitions(
        self,
        observed_phenotypes: list,
        disease_posteriors: Dict[str, float],
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
        all_phenotype_embeddings: torch.Tensor,
        phenotype_likelihoods: Dict[str, Dict[str, float]],
        observed_indices: Set[int],
        idx_to_phenotype: Dict[int, str],
        phenotype_to_idx: Dict[str, int],
        top_k: int = 20,
    ) -> list:
        """
        Compute blended IG rankings.

        Returns list of dicts with both VAE and Bayesian IG scores.
        """
        vae_results = self.vae.compute_all_information_gains(
            phenotype_gnn_embeddings,
            phenotype_values,
            mask,
            all_phenotype_embeddings,
            observed_indices,
            top_k=top_k * 2,
        )

        bayesian_results = self.bayesian.rank_all_phenotypes(
            disease_posteriors,
            phenotype_likelihoods,
            observed=set(observed_phenotypes),
            negated=set(),
        )

        vae_lookup = {r["phenotype_index"]: r["information_gain"] for r in vae_results}
        bayesian_lookup = {r["hpo_id"]: r["information_gain"] for r in bayesian_results}

        vae_max = max(vae_lookup.values()) if vae_lookup else 1.0
        bayes_max = max(bayesian_lookup.values()) if bayesian_lookup else 1.0

        all_indices = set(r["phenotype_index"] for r in vae_results)
        for r in bayesian_results:
            if r["hpo_id"] in phenotype_to_idx:
                all_indices.add(phenotype_to_idx[r["hpo_id"]])

        blended = []
        for idx in all_indices:
            hpo_id = idx_to_phenotype.get(idx)
            vae_ig = vae_lookup.get(idx, 0) / max(vae_max, 1e-8)
            bayes_ig = bayesian_lookup.get(hpo_id, 0) / max(bayes_max, 1e-8)
            combined = self.alpha * vae_ig + (1 - self.alpha) * bayes_ig

            blended.append({
                "phenotype_index": idx,
                "hpo_id": hpo_id,
                "ig_combined": combined,
                "ig_vae_raw": vae_lookup.get(idx, 0),
                "ig_bayesian_raw": bayesian_lookup.get(hpo_id, 0),
                "ig_vae_normalized": vae_ig,
                "ig_bayesian_normalized": bayes_ig,
            })

        blended.sort(key=lambda x: x["ig_combined"], reverse=True)

        # Guarantee top Bayesian items are represented. With high alpha the
        # VAE can otherwise crowd out all Bayesian phenotypes.
        BAYESIAN_QUOTA = 5
        top = blended[:top_k]
        top_hpos = {item["hpo_id"] for item in top}
        bayesian_top_hpos = [r["hpo_id"] for r in bayesian_results[:BAYESIAN_QUOTA]]
        missing = [
            item for item in blended[top_k:]
            if item["hpo_id"] in bayesian_top_hpos and item["hpo_id"] not in top_hpos
        ]
        if missing:
            top = top[:top_k - len(missing)] + missing

        return top

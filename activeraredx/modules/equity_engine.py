"""
Reconstruction Entropy Computer (Equity Layer 1).

Computes the VAE's uncertainty about unobserved phenotypes as a principled,
model-intrinsic data-quality metric. Replaces a separate equity classifier
with a byproduct of the VAE — zero additional training cost.

Decomposes uncertainty into aleatoric (inherent disease variability) vs.
epistemic (insufficient data), following Depeweg et al. (2018).
"""

import torch
import numpy as np
from typing import Dict


class ReconstructionEntropyComputer:
    """
    Compute the VAE's reconstruction entropy with uncertainty decomposition.

    High ALEATORIC entropy: the disease category is inherently variable.
    High EPISTEMIC entropy: the model doesn't have enough observations.
    The epistemic component is the equity-relevant signal.
    """

    def __init__(self, vae, n_mc_samples: int = 50):
        self.vae = vae
        self.n_mc_samples = n_mc_samples

    def compute(
        self,
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict:
        """
        Compute reconstruction entropy with uncertainty decomposition.

        Returns dict with:
            reconstruction_entropy: overall RE (0=perfect info, 1=max uncertainty)
            epistemic_uncertainty: from insufficient data
            aleatoric_uncertainty: inherent disease variability
            per_phenotype_entropy: (n_phenotypes,) entropy per phenotype
            data_quality_score: inverted for readability
            data_quality_group: HIGH / MEDIUM / LOW
        """
        self.vae.eval()
        with torch.no_grad():
            mu, logvar = self.vae.encode(
                phenotype_gnn_embeddings, phenotype_values, mask
            )

            phenotype_probs_samples = []
            for _ in range(self.n_mc_samples):
                z = self.vae.reparameterize(mu, logvar)
                probs = self.vae.decode_phenotypes(z)
                phenotype_probs_samples.append(probs)

            all_probs = torch.stack(phenotype_probs_samples).squeeze(1)
            mean_probs = all_probs.mean(dim=0)

            per_sample_entropy = (
                -all_probs * torch.log2(all_probs + 1e-10)
                - (1 - all_probs) * torch.log2(1 - all_probs + 1e-10)
            )
            aleatoric = per_sample_entropy.mean(dim=0)

            mean_entropy = (
                -mean_probs * torch.log2(mean_probs + 1e-10)
                - (1 - mean_probs) * torch.log2(1 - mean_probs + 1e-10)
            )

            epistemic = mean_entropy - aleatoric

            total_re = mean_entropy.mean().item()
            epistemic_re = epistemic.mean().item()
            aleatoric_re = aleatoric.mean().item()

            if total_re < 0.3:
                group = "HIGH"
                group_idx = 0
            elif total_re < 0.6:
                group = "MEDIUM"
                group_idx = 1
            else:
                group = "LOW"
                group_idx = 2

        return {
            "reconstruction_entropy": total_re,
            "epistemic_uncertainty": epistemic_re,
            "aleatoric_uncertainty": aleatoric_re,
            "per_phenotype_entropy": mean_entropy.cpu().numpy(),
            "per_phenotype_epistemic": epistemic.cpu().numpy(),
            "mean_predicted_probs": mean_probs.cpu().numpy(),
            "data_quality_score": 1.0 - min(total_re / 1.0, 1.0),
            "data_quality_group": group,
            "data_quality_group_idx": group_idx,
            "interpretation": self._interpret(total_re, epistemic_re, group),
        }

    @staticmethod
    def _interpret(total_re: float, epistemic_re: float, group: str) -> str:
        """Human-readable interpretation for clinician-facing output."""
        if group == "HIGH":
            return (
                "HIGH confidence: observed phenotypes provide strong signal "
                "for diagnosis. Proceed with differential."
            )
        elif group == "MEDIUM" and epistemic_re > 0.15:
            return (
                "MODERATE confidence: some phenotype categories remain "
                "uncertain due to incomplete documentation. Consider "
                "assessing unexamined body systems before finalizing."
            )
        elif group == "MEDIUM":
            return (
                "MODERATE confidence: inherent variability in candidate "
                "diseases limits certainty. Additional phenotyping may help."
            )
        elif epistemic_re > 0.2:
            return (
                "LOW confidence — DATA GAP DETECTED: model predictions "
                "disagree across samples, indicating insufficient phenotype "
                "documentation for reliable diagnosis. PRIORITY: gather more "
                "phenotypes before relying on this differential. See "
                "equity-adjusted recommendations below."
            )
        else:
            return (
                "LOW confidence: high inherent variability in this disease "
                "category. Consider broader workup including genetic testing."
            )

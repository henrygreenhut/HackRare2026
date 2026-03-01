"""
Partial VAE for Active Acquisition (EDDI-based).

Implements a Partial Variational Autoencoder with a permutation-invariant
set encoder (PointNet-style) that processes any arbitrary subset of observed
features. Based on EDDI (Ma et al., ICML 2019).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class PointNetEncoder(nn.Module):
    """
    Permutation-invariant set encoder from EDDI.

    Processes a variable-size set of (feature_embedding, value) pairs
    and produces a fixed-size representation via element-wise max pooling.

    For each observed feature i with GNN embedding e_i and value v_i:
        h_i = MLP([e_i; v_i])
    Aggregate: h = max_pool({h_1, ..., h_n})
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
    ):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_d, out_d))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
                layers.append(nn.LayerNorm(out_d))
        self.per_element_mlp = nn.Sequential(*layers)

    def forward(
        self,
        embeddings: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (batch, n_observed, gnn_dim)
            values: (batch, n_observed, 1) — binary present/absent
            mask: (batch, n_observed) — 1 for real, 0 for padding
        Returns:
            pooled: (batch, output_dim)
        """
        x = torch.cat([embeddings, values], dim=-1)
        h = self.per_element_mlp(x)
        h = h * mask.unsqueeze(-1)
        h_masked = h.masked_fill(~mask.bool().unsqueeze(-1), float("-inf"))
        pooled, _ = h_masked.max(dim=1)
        all_masked = ~mask.bool().any(dim=1)
        pooled[all_masked] = 0.0
        return pooled


class PartialVAE(nn.Module):
    """
    Partial Variational Autoencoder for rare disease active acquisition.

    Encoder: PointNetEncoder -> mu, log_sigma^2 (latent distribution)
    Decoder: MLP -> P(disease | z) over all candidate diseases
    Phenotype decoder: MLP -> P(phenotype_j | z) for imputation

    Training loss:
        ELBO = E_q(z|x_obs)[log p(x_all | z)] - beta * KL[q(z|x_obs) || p(z)]
             + lambda * CE(disease_pred, true_disease)
    """

    def __init__(
        self,
        n_phenotypes: int,
        n_diseases: int,
        gnn_embed_dim: int = 64,
        latent_dim: int = 32,
        encoder_hidden: int = 128,
        decoder_hidden: int = 256,
        beta: float = 1.0,
        disease_weight: float = 5.0,
    ):
        super().__init__()
        self.n_phenotypes = n_phenotypes
        self.n_diseases = n_diseases
        self.latent_dim = latent_dim
        self.beta = beta
        self.disease_weight = disease_weight

        self.set_encoder = PointNetEncoder(
            input_dim=gnn_embed_dim + 1,
            hidden_dim=encoder_hidden,
            output_dim=encoder_hidden,
        )

        self.fc_mu = nn.Linear(encoder_hidden, latent_dim)
        self.fc_logvar = nn.Linear(encoder_hidden, latent_dim)

        self.phenotype_decoder = nn.Sequential(
            nn.Linear(latent_dim, decoder_hidden),
            nn.ReLU(),
            nn.LayerNorm(decoder_hidden),
            nn.Linear(decoder_hidden, decoder_hidden),
            nn.ReLU(),
            nn.LayerNorm(decoder_hidden),
            nn.Linear(decoder_hidden, n_phenotypes),
            nn.Sigmoid(),
        )

        self.disease_decoder = nn.Sequential(
            nn.Linear(latent_dim, decoder_hidden),
            nn.ReLU(),
            nn.LayerNorm(decoder_hidden),
            nn.Linear(decoder_hidden, n_diseases),
        )

    def encode(
        self,
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observed phenotype set -> latent distribution parameters."""
        h = self.set_encoder(phenotype_gnn_embeddings, phenotype_values, mask)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + eps * sigma."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_phenotypes(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent -> phenotype presence probabilities."""
        return self.phenotype_decoder(z)

    def decode_disease(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent -> disease logits."""
        return self.disease_decoder(z)

    def forward(
        self,
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict:
        """Full forward pass returning all outputs for loss computation."""
        mu, logvar = self.encode(phenotype_gnn_embeddings, phenotype_values, mask)
        z = self.reparameterize(mu, logvar)
        phenotype_recon = self.decode_phenotypes(z)
        disease_logits = self.decode_disease(z)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "phenotype_recon": phenotype_recon,
            "disease_logits": disease_logits,
        }

    def compute_loss(
        self,
        outputs: dict,
        true_phenotype_vector: torch.Tensor,
        true_disease_index: torch.Tensor,
    ) -> dict:
        """
        Compute combined training loss.

        Reconstruction targets ALL phenotypes including masked ones, forcing the
        model to learn correlations.
        """
        recon_loss = F.binary_cross_entropy(
            outputs["phenotype_recon"], true_phenotype_vector, reduction="mean"
        )
        kl_loss = -0.5 * torch.mean(
            1 + outputs["logvar"] - outputs["mu"].pow(2) - outputs["logvar"].exp()
        )
        disease_loss = F.cross_entropy(
            outputs["disease_logits"], true_disease_index, reduction="mean"
        )
        total = recon_loss + self.beta * kl_loss + self.disease_weight * disease_loss
        return {
            "total": total,
            "recon": recon_loss.item(),
            "kl": kl_loss.item(),
            "disease_ce": disease_loss.item(),
        }

    def compute_information_gain(
        self,
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
        candidate_phenotype_embedding: torch.Tensor,
        candidate_phenotype_index: Optional[int] = None,
        n_mc_samples: int = 10,
    ) -> dict:
        """
        Compute the expected information gain from observing a new phenotype.

        Uses EDDI method: encode current obs, hypothetical positive/negative,
        and compute expected KL divergence in latent space. This captures
        phenotype correlations learned during training.
        """
        self.eval()
        with torch.no_grad():
            mu_0, logvar_0 = self.encode(phenotype_gnn_embeddings, phenotype_values, mask)

            emb_pos = torch.cat([phenotype_gnn_embeddings, candidate_phenotype_embedding], dim=1)
            val_pos = torch.cat(
                [phenotype_values, torch.ones(1, 1, 1, device=mask.device)], dim=1
            )
            mask_pos = torch.cat([mask, torch.ones(1, 1, device=mask.device)], dim=1)
            mu_pos, logvar_pos = self.encode(emb_pos, val_pos, mask_pos)

            val_neg = torch.cat(
                [phenotype_values, torch.zeros(1, 1, 1, device=mask.device)], dim=1
            )
            mu_neg, logvar_neg = self.encode(emb_pos, val_neg, mask_pos)

            p_positive = 0.5
            if candidate_phenotype_index is not None:
                z_samples = torch.stack(
                    [self.reparameterize(mu_0, logvar_0) for _ in range(n_mc_samples)]
                )
                candidate_probs = self.decode_phenotypes(z_samples)[
                    :, 0, candidate_phenotype_index
                ]
                p_positive = float(candidate_probs.mean().item())
                p_positive = float(np.clip(p_positive, 1e-6, 1 - 1e-6))

            kl_pos = self._kl_divergence(mu_pos, logvar_pos, mu_0, logvar_0)
            kl_neg = self._kl_divergence(mu_neg, logvar_neg, mu_0, logvar_0)
            p_negative = 1.0 - p_positive
            ig = p_positive * kl_pos + p_negative * kl_neg

        return {
            "information_gain": ig.item(),
            "p_positive": p_positive,
            "p_negative": p_negative,
            "kl_if_positive": kl_pos.item(),
            "kl_if_negative": kl_neg.item(),
        }

    def _kl_divergence(
        self,
        mu_1: torch.Tensor,
        logvar_1: torch.Tensor,
        mu_2: torch.Tensor,
        logvar_2: torch.Tensor,
    ) -> torch.Tensor:
        """KL[N(mu1, sigma1^2) || N(mu2, sigma2^2)] for diagonal Gaussians."""
        return 0.5 * torch.sum(
            logvar_2 - logvar_1
            + (logvar_1.exp() + (mu_1 - mu_2).pow(2)) / logvar_2.exp()
            - 1,
            dim=-1,
        )

    def compute_all_information_gains(
        self,
        phenotype_gnn_embeddings: torch.Tensor,
        phenotype_values: torch.Tensor,
        mask: torch.Tensor,
        all_phenotype_embeddings: torch.Tensor,
        observed_indices: set,
        top_k: int = 20,
        valid_indices: set = None,
    ) -> list:
        """Compute IG for all unobserved phenotypes and return top-K.

        Args:
            valid_indices: If provided, only compute IG for these phenotype
                indices.  Used to skip indices beyond the resolver's mapping
                (e.g. when the HPOA version drifts from training).
        """
        self.eval()
        results = []
        candidate_indices = valid_indices if valid_indices is not None else range(
            all_phenotype_embeddings.shape[0]
        )

        with torch.no_grad():
            for j in candidate_indices:
                if j in observed_indices:
                    continue
                candidate_emb = all_phenotype_embeddings[j].unsqueeze(0).unsqueeze(0)
                ig_result = self.compute_information_gain(
                    phenotype_gnn_embeddings=phenotype_gnn_embeddings,
                    phenotype_values=phenotype_values,
                    mask=mask,
                    candidate_phenotype_embedding=candidate_emb,
                    candidate_phenotype_index=j,
                )
                ig_result["phenotype_index"] = j
                results.append(ig_result)

        results.sort(key=lambda x: x["information_gain"], reverse=True)
        return results[:top_k]


class TemperatureScaledVAE(nn.Module):
    """
    Post-hoc temperature scaling wrapper for VAE disease logits.

    Divides disease_logits by a learned temperature parameter to improve
    calibration when ECE is high. Temperature > 1 softens predictions
    (reduces overconfidence), temperature < 1 sharpens them.
    """

    def __init__(self, vae: PartialVAE, temperature: float = 1.0):
        super().__init__()
        self.vae = vae
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(self, *args, **kwargs):
        out = self.vae(*args, **kwargs)
        out["disease_logits"] = out["disease_logits"] / self.temperature
        return out

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.vae, name)

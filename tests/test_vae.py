"""Tests for the Partial VAE."""

import torch
import pytest
from activeraredx.models.partial_vae import PartialVAE, PointNetEncoder


class TestPointNetEncoder:
    def test_forward(self):
        encoder = PointNetEncoder(input_dim=17, hidden_dim=32, output_dim=16)
        embeddings = torch.randn(2, 5, 16)
        values = torch.ones(2, 5, 1)
        mask = torch.ones(2, 5)
        result = encoder(embeddings, values, mask)
        assert result.shape == (2, 16)

    def test_variable_length(self):
        encoder = PointNetEncoder(input_dim=17, hidden_dim=32, output_dim=16)
        embeddings = torch.randn(2, 5, 16)
        values = torch.ones(2, 5, 1)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.float)
        result = encoder(embeddings, values, mask)
        assert result.shape == (2, 16)


class TestPartialVAE:
    def setup_method(self):
        self.vae = PartialVAE(
            n_phenotypes=100, n_diseases=50, gnn_embed_dim=16,
            latent_dim=8, encoder_hidden=32, decoder_hidden=64,
        )

    def test_forward(self):
        emb = torch.randn(2, 5, 16)
        val = torch.ones(2, 5, 1)
        mask = torch.ones(2, 5)
        out = self.vae(emb, val, mask)

        assert "mu" in out
        assert "logvar" in out
        assert "z" in out
        assert "phenotype_recon" in out
        assert "disease_logits" in out
        assert out["mu"].shape == (2, 8)
        assert out["phenotype_recon"].shape == (2, 100)
        assert out["disease_logits"].shape == (2, 50)

    def test_reparameterize(self):
        mu = torch.zeros(2, 8)
        logvar = torch.zeros(2, 8)
        z = self.vae.reparameterize(mu, logvar)
        assert z.shape == (2, 8)

    def test_compute_loss(self):
        emb = torch.randn(2, 5, 16)
        val = torch.ones(2, 5, 1)
        mask = torch.ones(2, 5)
        out = self.vae(emb, val, mask)

        true_vec = torch.zeros(2, 100)
        true_vec[:, :5] = 1.0
        disease_idx = torch.tensor([0, 1])

        losses = self.vae.compute_loss(out, true_vec, disease_idx)
        assert "total" in losses
        assert "recon" in losses
        assert "kl" in losses
        assert "disease_ce" in losses
        assert losses["total"].item() > 0

    def test_information_gain(self):
        emb = torch.randn(1, 3, 16)
        val = torch.ones(1, 3, 1)
        mask = torch.ones(1, 3)
        candidate = torch.randn(1, 1, 16)

        ig = self.vae.compute_information_gain(emb, val, mask, candidate, n_mc_samples=5)
        assert "information_gain" in ig
        assert ig["information_gain"] >= 0

    def test_phenotype_probs_in_range(self):
        emb = torch.randn(1, 3, 16)
        val = torch.ones(1, 3, 1)
        mask = torch.ones(1, 3)
        out = self.vae(emb, val, mask)

        assert out["phenotype_recon"].min() >= 0
        assert out["phenotype_recon"].max() <= 1

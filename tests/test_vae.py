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

    def test_information_gain_weighting_uses_p_positive(self, monkeypatch):
        emb = torch.randn(1, 3, 16)
        val = torch.ones(1, 3, 1)
        mask = torch.ones(1, 3)
        candidate = torch.randn(1, 1, 16)
        candidate_idx = 7

        monkeypatch.setattr(
            self.vae,
            "encode",
            lambda *_args, **_kwargs: (torch.zeros(1, 8), torch.zeros(1, 8)),
        )
        monkeypatch.setattr(
            self.vae,
            "reparameterize",
            lambda mu, _logvar: torch.zeros_like(mu),
        )

        def fake_decode(z):
            k = z.shape[0]
            probs = torch.zeros(k, 1, 100)
            probs[:, 0, candidate_idx] = 0.9
            return probs

        monkeypatch.setattr(self.vae, "decode_phenotypes", fake_decode)

        call_count = {"n": 0}

        def fake_kl(*_args, **_kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return torch.tensor([2.0])
            return torch.tensor([0.1])

        monkeypatch.setattr(self.vae, "_kl_divergence", fake_kl)

        out = self.vae.compute_information_gain(
            emb,
            val,
            mask,
            candidate,
            candidate_phenotype_index=candidate_idx,
            n_mc_samples=10,
        )
        assert out["p_positive"] == pytest.approx(0.9, abs=1e-6)
        assert out["information_gain"] == pytest.approx(1.81, abs=1e-6)
        assert out["information_gain"] != pytest.approx(1.05, abs=1e-6)

    def test_information_gain_mc_probability_estimate(self, monkeypatch):
        emb = torch.randn(1, 3, 16)
        val = torch.ones(1, 3, 1)
        mask = torch.ones(1, 3)
        candidate = torch.randn(1, 1, 16)
        candidate_idx = 2

        monkeypatch.setattr(
            self.vae,
            "encode",
            lambda *_args, **_kwargs: (torch.zeros(1, 8), torch.zeros(1, 8)),
        )
        monkeypatch.setattr(
            self.vae,
            "reparameterize",
            lambda mu, _logvar: torch.zeros_like(mu),
        )

        def fake_decode(z):
            k = z.shape[0]
            probs = torch.zeros(k, 1, 100)
            probs[:, 0, candidate_idx] = torch.linspace(0.1, 1.0, steps=k)
            return probs

        monkeypatch.setattr(self.vae, "decode_phenotypes", fake_decode)
        monkeypatch.setattr(self.vae, "_kl_divergence", lambda *_args, **_kwargs: torch.tensor([1.0]))

        out = self.vae.compute_information_gain(
            emb,
            val,
            mask,
            candidate,
            candidate_phenotype_index=candidate_idx,
            n_mc_samples=10,
        )

        assert out["p_positive"] == pytest.approx(0.55, abs=1e-6)
        assert out["p_negative"] == pytest.approx(0.45, abs=1e-6)

    def test_phenotype_probs_in_range(self):
        emb = torch.randn(1, 3, 16)
        val = torch.ones(1, 3, 1)
        mask = torch.ones(1, 3)
        out = self.vae(emb, val, mask)

        assert out["phenotype_recon"].min() >= 0
        assert out["phenotype_recon"].max() <= 1

"""Tests for Reconstruction Entropy Computer."""

import torch
import pytest
from activeraredx.models.partial_vae import PartialVAE
from activeraredx.modules.equity_engine import ReconstructionEntropyComputer


class TestReconstructionEntropy:
    def setup_method(self):
        self.vae = PartialVAE(
            n_phenotypes=50, n_diseases=20, gnn_embed_dim=16,
            latent_dim=8, encoder_hidden=32, decoder_hidden=64,
        )
        self.re_computer = ReconstructionEntropyComputer(self.vae, n_mc_samples=10)

    def test_compute_returns_valid_dict(self):
        emb = torch.randn(1, 5, 16)
        val = torch.ones(1, 5, 1)
        mask = torch.ones(1, 5)
        result = self.re_computer.compute(emb, val, mask)

        assert "reconstruction_entropy" in result
        assert "epistemic_uncertainty" in result
        assert "aleatoric_uncertainty" in result
        assert "data_quality_group" in result
        assert "interpretation" in result

    def test_re_in_valid_range(self):
        emb = torch.randn(1, 5, 16)
        val = torch.ones(1, 5, 1)
        mask = torch.ones(1, 5)
        result = self.re_computer.compute(emb, val, mask)

        assert 0 <= result["reconstruction_entropy"] <= 1.0
        assert result["data_quality_score"] >= 0

    def test_group_assignment(self):
        emb = torch.randn(1, 5, 16)
        val = torch.ones(1, 5, 1)
        mask = torch.ones(1, 5)
        result = self.re_computer.compute(emb, val, mask)

        assert result["data_quality_group"] in ("HIGH", "MEDIUM", "LOW")

    def test_per_phenotype_entropy_shape(self):
        emb = torch.randn(1, 5, 16)
        val = torch.ones(1, 5, 1)
        mask = torch.ones(1, 5)
        result = self.re_computer.compute(emb, val, mask)

        assert len(result["per_phenotype_entropy"]) == 50

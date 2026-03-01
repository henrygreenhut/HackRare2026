"""Tests for the GNN encoder."""

import torch
import pytest
from activeraredx.models.gnn_encoder import KnowledgeGraphGNN


class TestKnowledgeGraphGNN:
    def test_init(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        assert model is not None
        assert model.num_layers == 2

    def test_parameter_count(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0

    def test_encode_patient_mean(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        embeddings = torch.randn(100, 16)
        indices = [0, 5, 10]
        result = model.encode_patient(embeddings, indices, pooling="mean")
        assert result.shape == (16,)

    def test_encode_patient_max(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        embeddings = torch.randn(100, 16)
        result = model.encode_patient(embeddings, [1, 2, 3], pooling="max")
        assert result.shape == (16,)

    def test_encode_patient_attention(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        embeddings = torch.randn(100, 16)
        result = model.encode_patient(embeddings, [1, 2], pooling="attention")
        assert result.shape == (16,)

    def test_encode_patient_empty(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        embeddings = torch.randn(100, 16)
        result = model.encode_patient(embeddings, [], pooling="mean")
        assert result.shape == (16,)
        assert torch.all(result == 0)

    def test_encode_patient_invalid_pooling(self):
        model = KnowledgeGraphGNN(in_channels=16, hidden_channels=32, out_channels=16, num_layers=2)
        embeddings = torch.randn(100, 16)
        with pytest.raises(ValueError):
            model.encode_patient(embeddings, [0], pooling="invalid")

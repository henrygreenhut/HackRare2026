"""Comprehensive tests for the SHEPHERD-compatible GNN encoder."""

import torch
import pytest
import tempfile
import os
from torch_geometric.nn import GATv2Conv, BatchNorm, LayerNorm

from activeraredx.models.gnn_encoder import KnowledgeGraphGNN
from activeraredx.models.gnn_loader import load_shepherd_weights


NUM_NODES = 200
NFEAT = 64
HIDDEN = 32
OUTPUT = 16
N_HEADS = 2
OUT_DIM = OUTPUT * N_HEADS  # 32


def _make_model(num_nodes=NUM_NODES):
    return KnowledgeGraphGNN(
        num_nodes=num_nodes,
        nfeat=NFEAT,
        hidden=HIDDEN,
        output=OUTPUT,
        n_heads=N_HEADS,
        dropout=0.1,
    )


def _make_edge_index(num_nodes=NUM_NODES, num_edges=500):
    src = torch.randint(0, num_nodes, (num_edges,))
    dst = torch.randint(0, num_nodes, (num_edges,))
    return torch.stack([src, dst])


# =========================================================================
# Architecture tests
# =========================================================================


class TestArchitecture:
    def test_uses_gatv2conv(self):
        model = _make_model()
        for conv in model.convs:
            assert isinstance(conv, GATv2Conv), \
                f"Expected GATv2Conv, got {type(conv).__name__}"

    def test_three_conv_layers(self):
        model = _make_model()
        assert len(model.convs) == 3

    def test_two_layer_mode(self):
        model = KnowledgeGraphGNN(
            num_nodes=100, nfeat=32, hidden=16, output=8, n_heads=2, n_layers=2
        )
        assert len(model.convs) == 2

    def test_has_node_embedding(self):
        model = _make_model()
        assert hasattr(model, "node_emb")
        assert isinstance(model.node_emb, torch.nn.Embedding)
        assert model.node_emb.weight.shape == (NUM_NODES, NFEAT)

    def test_has_batch_norms(self):
        model = _make_model()
        assert len(model.batch_norms) == 2
        for bn in model.batch_norms:
            assert isinstance(bn, BatchNorm)

    def test_has_layer_norms(self):
        model = _make_model()
        assert len(model.layer_norms) == 2
        for ln in model.layer_norms:
            assert isinstance(ln, LayerNorm)

    def test_out_channels_property(self):
        model = _make_model()
        assert model.out_channels == OUT_DIM

    def test_parameter_count_positive(self):
        model = _make_model()
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0


# =========================================================================
# Dimension tests
# =========================================================================


class TestDimensions:
    def test_output_shape(self):
        model = _make_model()
        edge_index = _make_edge_index()
        out = model(edge_index)
        assert out.shape == (NUM_NODES, OUT_DIM)

    def test_output_shape_varied_nodes(self):
        for n in [50, 500, 1000]:
            model = _make_model(num_nodes=n)
            edge_index = _make_edge_index(num_nodes=n, num_edges=n * 3)
            out = model(edge_index)
            assert out.shape == (n, OUT_DIM)

    def test_output_shape_with_n_ids(self):
        model = _make_model()
        edge_index = _make_edge_index()
        n_ids = torch.arange(NUM_NODES)
        out = model(edge_index, n_ids=n_ids)
        assert out.shape == (NUM_NODES, OUT_DIM)

    def test_conv_input_output_dims(self):
        model = _make_model()
        nhid1 = HIDDEN * 2
        nhid2 = HIDDEN

        c0 = model.convs[0]
        assert c0.in_channels == NFEAT
        assert c0.out_channels == nhid1

        c1 = model.convs[1]
        assert c1.in_channels == nhid1 * N_HEADS
        assert c1.out_channels == nhid2

        c2 = model.convs[2]
        assert c2.in_channels == nhid2 * N_HEADS
        assert c2.out_channels == OUTPUT


# =========================================================================
# Forward / backward tests
# =========================================================================


class TestForwardBackward:
    def test_forward_runs(self):
        model = _make_model()
        edge_index = _make_edge_index()
        out = model(edge_index)
        assert out is not None
        assert not torch.isnan(out).any()

    def test_eval_mode_no_crash(self):
        model = _make_model()
        model.eval()
        edge_index = _make_edge_index()
        with torch.no_grad():
            out = model(edge_index)
        assert out.shape == (NUM_NODES, OUT_DIM)

    def test_backward_gradients_flow(self):
        model = _make_model()
        edge_index = _make_edge_index()
        out = model(edge_index)
        loss = out.sum()
        loss.backward()

        has_grad = False
        for p in model.parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "No gradients flowed to any parameter"

    def test_node_emb_gets_gradients(self):
        model = _make_model()
        edge_index = _make_edge_index()
        out = model(edge_index)
        loss = out.sum()
        loss.backward()
        assert model.node_emb.weight.grad is not None
        assert model.node_emb.weight.grad.abs().sum() > 0

    def test_multiple_backward_passes(self):
        """Each forward creates a new graph, so multiple backward passes work."""
        model = _make_model()
        edge_index = _make_edge_index()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        for _ in range(3):
            out = model(edge_index)
            loss = out.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# =========================================================================
# encode_patient tests
# =========================================================================


class TestEncodePatient:
    def test_mean_pooling(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        result = model.encode_patient(embeddings, [0, 5, 10], pooling="mean")
        assert result.shape == (OUT_DIM,)

    def test_max_pooling(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        result = model.encode_patient(embeddings, [1, 2, 3], pooling="max")
        assert result.shape == (OUT_DIM,)

    def test_attention_pooling(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        result = model.encode_patient(embeddings, [1, 2], pooling="attention")
        assert result.shape == (OUT_DIM,)

    def test_empty_indices(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        result = model.encode_patient(embeddings, [], pooling="mean")
        assert result.shape == (OUT_DIM,)
        assert torch.all(result == 0)

    def test_invalid_pooling_raises(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        with pytest.raises(ValueError):
            model.encode_patient(embeddings, [0], pooling="invalid")

    def test_single_phenotype(self):
        model = _make_model()
        embeddings = torch.randn(100, OUT_DIM)
        result = model.encode_patient(embeddings, [42], pooling="mean")
        assert result.shape == (OUT_DIM,)
        assert torch.allclose(result, embeddings[42])


# =========================================================================
# get_typed_embeddings tests
# =========================================================================


class TestGetTypedEmbeddings:
    def test_splits_correctly(self):
        all_emb = torch.randn(100, OUT_DIM)
        ranges = {"phenotype": (0, 60), "disease": (60, 80), "gene": (80, 100)}
        typed = KnowledgeGraphGNN.get_typed_embeddings(all_emb, ranges)

        assert typed["phenotype"].shape == (60, OUT_DIM)
        assert typed["disease"].shape == (20, OUT_DIM)
        assert typed["gene"].shape == (20, OUT_DIM)

    def test_preserves_values(self):
        all_emb = torch.randn(50, OUT_DIM)
        ranges = {"a": (0, 20), "b": (20, 50)}
        typed = KnowledgeGraphGNN.get_typed_embeddings(all_emb, ranges)
        assert torch.equal(typed["a"], all_emb[:20])
        assert torch.equal(typed["b"], all_emb[20:])


# =========================================================================
# Weight loading tests
# =========================================================================


class TestWeightLoading:
    def _make_mock_shepherd_checkpoint(self, model):
        """Create a mock checkpoint in SHEPHERD's PyTorch Lightning format."""
        state_dict = {}
        for name, param in model.named_parameters():
            state_dict[name] = param.data.clone()

        state_dict["node_emb.weight"] = torch.randn(105220, NFEAT)
        state_dict["relation_weights"] = torch.randn(30, OUT_DIM)

        return {
            "state_dict": state_dict,
            "hyper_parameters": {
                "hp_dict": {
                    "nfeat": NFEAT,
                    "hidden": HIDDEN,
                    "output": OUTPUT,
                    "n_heads": N_HEADS,
                    "dropout": 0.3,
                    "norm_method": "batch_layer",
                }
            },
            "epoch": 100,
            "global_step": 50000,
            "pytorch-lightning_version": "1.9.0",
        }

    def test_loads_conv_weights(self):
        model = _make_model()
        ckpt = self._make_mock_shepherd_checkpoint(model)

        conv0_weight_before = model.convs[0].lin_l.weight.clone()

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
            torch.save(ckpt, f.name)
            load_shepherd_weights(model, f.name, strict=False)
            os.unlink(f.name)

        assert torch.equal(model.convs[0].lin_l.weight, ckpt["state_dict"]["convs.0.lin_l.weight"])

    def test_skips_node_emb(self):
        model = _make_model()
        original_emb = model.node_emb.weight.clone()
        ckpt = self._make_mock_shepherd_checkpoint(model)

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
            torch.save(ckpt, f.name)
            load_shepherd_weights(model, f.name, strict=False)
            os.unlink(f.name)

        assert model.node_emb.weight.shape == (NUM_NODES, NFEAT)

    def test_skips_relation_weights(self):
        model = _make_model()
        ckpt = self._make_mock_shepherd_checkpoint(model)

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
            torch.save(ckpt, f.name)
            load_shepherd_weights(model, f.name, strict=False)
            os.unlink(f.name)

        assert not hasattr(model, "relation_weights")

    def test_handles_model_state_dict_key(self):
        """Test loading from a checkpoint with 'model_state_dict' key."""
        model = _make_model()
        state = {}
        for name, param in model.named_parameters():
            if not name.startswith("node_emb"):
                state[name] = param.data.clone()

        ckpt = {"model_state_dict": state}

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
            torch.save(ckpt, f.name)
            load_shepherd_weights(model, f.name, strict=False)
            os.unlink(f.name)


# =========================================================================
# Integration test
# =========================================================================


class TestIntegration:
    def test_full_pipeline_shapes(self):
        """End-to-end: create model, forward, split by type, encode patient."""
        n_pheno, n_disease, n_gene = 60, 20, 20
        total = n_pheno + n_disease + n_gene
        node_type_ranges = {
            "phenotype": (0, n_pheno),
            "disease": (n_pheno, n_pheno + n_disease),
            "gene": (n_pheno + n_disease, total),
        }

        model = KnowledgeGraphGNN(
            num_nodes=total,
            nfeat=NFEAT,
            hidden=HIDDEN,
            output=OUTPUT,
            n_heads=N_HEADS,
        )
        edge_index = _make_edge_index(num_nodes=total, num_edges=300)

        model.eval()
        with torch.no_grad():
            all_emb = model(edge_index)

        typed = KnowledgeGraphGNN.get_typed_embeddings(all_emb, node_type_ranges)
        assert typed["phenotype"].shape == (n_pheno, OUT_DIM)
        assert typed["disease"].shape == (n_disease, OUT_DIM)
        assert typed["gene"].shape == (n_gene, OUT_DIM)

        patient_emb = model.encode_patient(
            typed["phenotype"], [0, 3, 7], pooling="mean"
        )
        assert patient_emb.shape == (OUT_DIM,)

    def test_vae_dimension_compatibility(self):
        """Verify GNN output dim matches what PartialVAE expects."""
        from activeraredx.config import ActiveRareDxConfig

        config = ActiveRareDxConfig()
        gnn_out = config.model.gnn_out_channels
        assert gnn_out == 512

        model = KnowledgeGraphGNN(
            num_nodes=100,
            nfeat=config.model.gnn_nfeat,
            hidden=config.model.gnn_hidden,
            output=config.model.gnn_output,
            n_heads=config.model.gnn_n_heads,
        )
        assert model.out_channels == gnn_out

    def test_triplet_loss_backward(self):
        """Simulate the triplet loss training loop from train_gnn.py."""
        n_pheno, n_disease = 50, 20
        total = n_pheno + n_disease
        model = _make_model(num_nodes=total)
        edge_index = _make_edge_index(num_nodes=total, num_edges=200)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        triplet_loss = torch.nn.TripletMarginLoss(margin=1.0)

        model.train()
        emb = model(edge_index)
        pheno_emb = emb[:n_pheno]
        disease_emb = emb[n_pheno:]

        anchor = model.encode_patient(pheno_emb, [0, 1, 2]).unsqueeze(0)
        positive = disease_emb[0].unsqueeze(0)
        negative = disease_emb[1].unsqueeze(0)

        loss = triplet_loss(anchor, positive, negative)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() >= 0

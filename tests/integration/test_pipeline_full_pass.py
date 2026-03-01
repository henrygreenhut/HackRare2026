"""Boundary integration tests for end-to-end pipeline pass-through."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import torch

from activeraredx.models.equitable_conformal import EquitableConformalWrapper
from activeraredx.pipeline import ActiveRareDxPipeline


class _ResolverBoundaryStub:
    def __init__(self):
        self.phenotype_to_idx = {"HP:0001382": 0, "HP:0000974": 1}
        self.idx_to_phenotype = {0: "HP:0001382", 1: "HP:0000974"}
        self.disease_to_idx = {"OMIM:100100": 0, "OMIM:200200": 1}
        self.idx_to_disease = {0: "OMIM:100100", 1: "OMIM:200200"}
        self.hpo_category_map = {"HP:0001382": "skeletal", "HP:0000974": "skin"}

    def resolve(self, differential, observed, negated):
        _ = (differential, observed, negated)
        return {
            "phenotype_disease_matrix": np.array([[0.8, 0.1], [0.2, 0.7]], dtype=float),
            "disease_profiles": {
                "OMIM:100100": {"HP:0001382": 0.8},
                "OMIM:200200": {"HP:0000974": 0.7},
            },
        }

    def get_name(self, hpo_id):
        return {"HP:0001382": "Joint hypermobility", "HP:0000974": "Abnormal skin texture"}.get(
            hpo_id, hpo_id
        )


class _AssertingVAE:
    def __init__(self, expected_embed_dim):
        self.expected_embed_dim = expected_embed_dim

    def __call__(self, obs_emb, obs_val, obs_mask):
        _ = (obs_val, obs_mask)
        assert obs_emb.shape[-1] == self.expected_embed_dim
        logits = torch.tensor([[1.2, 0.8]], dtype=torch.float32)
        recon = torch.tensor([[0.55, 0.45]], dtype=torch.float32)
        return {"disease_logits": logits, "phenotype_recon": recon}


def _make_boundary_pipeline():
    pipe = ActiveRareDxPipeline.__new__(ActiveRareDxPipeline)
    pipe.config = SimpleNamespace(
        model=SimpleNamespace(lambda_blend=0.5, gnn_out_channels=2, vae_latent_dim=32)
    )
    pipe.device = torch.device("cpu")
    pipe.cost_sensitivity = 0.3
    pipe.phenotype_resolver = _ResolverBoundaryStub()
    pipe.phenotype_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    pipe._gnn_embed_dim = 2
    pipe.vae = _AssertingVAE(expected_embed_dim=2)
    pipe.deeprare = SimpleNamespace(diagnose=AsyncMock(return_value={
        "differential": [
            {"disease_id": "OMIM:100100", "confidence": 0.6},
            {"disease_id": "OMIM:200200", "confidence": 0.4},
        ],
        "raw_reasoning": {},
    }))
    pipe.re_computer = SimpleNamespace(compute=MagicMock(return_value={
        "reconstruction_entropy": 0.28,
        "epistemic_uncertainty": 0.12,
        "aleatoric_uncertainty": 0.20,
        "data_quality_score": 0.79,
        "data_quality_group": "HIGH",
        "interpretation": "well-documented",
        "per_phenotype_epistemic": {"HP:0001382": 0.1},
    }))
    pipe.action_mapper = SimpleNamespace(
        map_phenotype_to_action=MagicMock(return_value={
            "action_type": "targeted_exam",
            "detail": "Perform skin and joint examination",
            "cost_tier": 1,
        }),
        compute_cost_efficiency=MagicMock(side_effect=lambda ig, tier, cs: ig / (tier + cs)),
    )
    pipe.equity_steerer = SimpleNamespace(steer=MagicMock(side_effect=lambda **kwargs: kwargs["ig_rankings"]))
    pipe.reanalysis = SimpleNamespace(check_reanalysis=MagicMock(return_value={
        "reanalysis_recommended": False,
        "reason": "recent_test",
        "new_associations": [],
        "days_since_test": 12,
    }))
    pipe.wwcmm = SimpleNamespace(generate=MagicMock(return_value={"items": []}))
    pipe.dual_ig = SimpleNamespace(
        alpha=0.6,
        rank_acquisitions=MagicMock(return_value=[{
            "hpo_id": "HP:0000974",
            "ig_combined": 0.42,
            "ig_vae_raw": 0.30,
            "ig_bayesian_raw": 0.12,
        }]),
    )

    conformal = EquitableConformalWrapper(alpha=0.10, n_groups=3)
    conformal.group_thresholds = {0: 0.8, 1: 0.85, 2: 0.9}
    conformal.group_sizes = {0: 20, 1: 20, 2: 20}
    conformal.global_threshold = 0.82
    conformal.empirical_coverage_by_group = {0: 0.89, 1: 0.91, 2: 0.90}
    conformal.calibration_gap_by_group = {0: 0.01, 1: 0.01, 2: 0.00}
    pipe.conformal = conformal
    return pipe


def test_boundary_full_pass_outputs_protocol_and_calibration(monkeypatch):
    pipe = _make_boundary_pipeline()
    monkeypatch.setattr(
        "activeraredx.pipeline.EquityAwareAcquisitionSteerer.summarize_steering",
        staticmethod(lambda *_args, **_kwargs: {"steered": False}),
    )

    result = asyncio.run(pipe.analyze({
        "patient_id": "boundary_01",
        "observed_phenotypes": ["HP:0001382", "HP:0000974"],
    }))

    assert result["patient_id"] == "boundary_01"
    assert result["next_best_steps"]
    assert result["next_recommended_protocol"]["recommended_hpo_id"] == result["next_best_steps"][0]["hpo_id"]
    assert "calibration_gap" in result["prediction_set"]
    assert result["prediction_set"]["target_coverage"] == 0.9


def test_unknown_hpo_path_uses_configured_embedding_dimension(monkeypatch):
    pipe = _make_boundary_pipeline()
    monkeypatch.setattr(
        "activeraredx.pipeline.EquityAwareAcquisitionSteerer.summarize_steering",
        staticmethod(lambda *_args, **_kwargs: {}),
    )

    result = asyncio.run(pipe.analyze({
        "patient_id": "boundary_unknown_hpo",
        "observed_phenotypes": ["HP:DOES_NOT_EXIST"],
    }))

    assert result["patient_id"] == "boundary_unknown_hpo"
    assert "fused_differential" in result


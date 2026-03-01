"""Stage-mock orchestration tests for ActiveRareDx pipeline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import torch

from activeraredx.pipeline import ActiveRareDxPipeline


class _ResolverStub:
    def __init__(self):
        self.phenotype_to_idx = {"HP:0001382": 0, "HP:0000974": 1}
        self.idx_to_phenotype = {0: "HP:0001382", 1: "HP:0000974"}
        self.disease_to_idx = {"OMIM:100100": 0, "OMIM:200200": 1}
        self.idx_to_disease = {0: "OMIM:100100", 1: "OMIM:200200"}
        self.hpo_category_map = {
            "HP:0001382": "skeletal",
            "HP:0000974": "skin",
            "HP:0001519": "growth",
        }

    def resolve(self, *_args, **_kwargs):
        return {
            "phenotype_disease_matrix": np.ones((2, 2), dtype=float),
            "disease_profiles": {
                "OMIM:100100": {"HP:0001382": 0.8},
                "OMIM:200200": {"HP:0000974": 0.6},
            },
        }

    def get_name(self, hpo_id):
        return {
            "HP:0001382": "Joint hypermobility",
            "HP:0000974": "Abnormal skin texture",
            "HP:0001519": "Short stature",
        }.get(hpo_id, hpo_id)


class _VAEStub:
    def __call__(self, obs_emb, obs_val, obs_mask):
        _ = (obs_emb, obs_val, obs_mask)
        logits = torch.tensor([[2.0, 0.5]], dtype=torch.float32)
        recon = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
        return {"disease_logits": logits, "phenotype_recon": recon}


def _build_pipeline():
    pipe = ActiveRareDxPipeline.__new__(ActiveRareDxPipeline)
    pipe.config = SimpleNamespace(
        model=SimpleNamespace(lambda_blend=0.5, gnn_out_channels=2, vae_latent_dim=32)
    )
    pipe.device = torch.device("cpu")
    pipe.cost_sensitivity = 0.3
    pipe.phenotype_resolver = _ResolverStub()
    pipe.phenotype_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    pipe.vae = _VAEStub()
    pipe.deeprare = SimpleNamespace(diagnose=AsyncMock(return_value={
        "differential": [
            {"disease_id": "OMIM:100100", "confidence": 0.6},
            {"disease_id": "OMIM:200200", "confidence": 0.4},
        ]
    }))
    pipe.re_computer = SimpleNamespace(compute=MagicMock(return_value={
        "reconstruction_entropy": 0.25,
        "epistemic_uncertainty": 0.1,
        "aleatoric_uncertainty": 0.2,
        "data_quality_score": 0.8,
        "data_quality_group": "HIGH",
        "interpretation": "well-documented",
        "per_phenotype_epistemic": {"HP:0001519": 0.2},
    }))
    pipe.action_mapper = SimpleNamespace(
        map_phenotype_to_action=MagicMock(return_value={
            "action_type": "targeted_exam",
            "detail": "Assess growth trajectory",
            "cost_tier": 1,
        }),
        compute_cost_efficiency=MagicMock(side_effect=lambda ig, tier, cs: ig / max(tier + cs, 1e-6)),
    )
    pipe.equity_steerer = SimpleNamespace(
        steer=MagicMock(side_effect=lambda **kwargs: kwargs["ig_rankings"]),
    )
    pipe.reanalysis = SimpleNamespace(check_reanalysis=MagicMock(return_value={
        "reanalysis_recommended": False,
        "reason": "recent_test",
        "new_associations": [],
        "days_since_test": 30,
    }))
    pipe.wwcmm = SimpleNamespace(generate=MagicMock(return_value={"items": []}))
    return pipe


def test_analyze_uses_fused_scores_for_conformal_and_ig(monkeypatch):
    pipe = _build_pipeline()

    fused_vector = np.array([0.2, 0.8], dtype=float)
    monkeypatch.setattr(pipe, "fuse_disease_scores", MagicMock(return_value=fused_vector))

    captured = {}
    def _rank_acquisitions(**kwargs):
        captured["ig_posteriors"] = kwargs["disease_posteriors"]
        return [{
            "hpo_id": "HP:0001519",
            "ig_combined": 0.3,
            "ig_vae_raw": 0.2,
            "ig_bayesian_raw": 0.1,
        }]

    pipe.dual_ig = SimpleNamespace(
        alpha=0.6,
        rank_acquisitions=MagicMock(side_effect=_rank_acquisitions),
    )

    pipe.conformal = SimpleNamespace(
        alpha=0.1,
        n_groups=3,
        predict_set=MagicMock(side_effect=lambda scores, reconstruction_entropy: {
            "prediction_set_indices": [1],
            "set_size": 1,
            "coverage_guarantee": 0.9,
            "target_coverage": 0.9,
            "empirical_coverage": 0.88,
            "calibration_gap": 0.02,
            "data_quality_group": "HIGH",
            "group_threshold": 0.8,
            "global_threshold": 0.78,
            "calibration_group_size": 20,
            "note": f"{float(reconstruction_entropy):.2f}",
            "_scores": scores.tolist(),
        }),
        get_coverage_report=MagicMock(return_value={}),
    )

    monkeypatch.setattr(
        "activeraredx.pipeline.EquityAwareAcquisitionSteerer.summarize_steering",
        staticmethod(lambda *_args, **_kwargs: {"steered": False}),
    )

    result = asyncio.run(pipe.analyze({
        "patient_id": "stage_mock_01",
        "observed_phenotypes": ["HP:0001382", "HP:0000974"],
    }))

    predict_call = pipe.conformal.predict_set.call_args
    np.testing.assert_allclose(predict_call.args[0], fused_vector)

    assert captured["ig_posteriors"]["OMIM:100100"] == 0.2
    assert captured["ig_posteriors"]["OMIM:200200"] == 0.8
    assert result["prediction_set"]["calibration_gap"] == 0.02


def test_protocol_output_matches_top_recommendation(monkeypatch):
    pipe = _build_pipeline()
    monkeypatch.setattr(pipe, "fuse_disease_scores", MagicMock(return_value=np.array([0.7, 0.3])))

    pipe.dual_ig = SimpleNamespace(
        alpha=0.6,
        rank_acquisitions=MagicMock(return_value=[{
            "hpo_id": "HP:0001519",
            "ig_combined": 0.55,
            "ig_vae_raw": 0.40,
            "ig_bayesian_raw": 0.15,
        }]),
    )
    pipe.conformal = SimpleNamespace(
        alpha=0.1,
        n_groups=3,
        predict_set=MagicMock(return_value={
            "prediction_set_indices": [0],
            "set_size": 1,
            "coverage_guarantee": 0.9,
            "target_coverage": 0.9,
            "empirical_coverage": 0.89,
            "calibration_gap": 0.01,
            "data_quality_group": "HIGH",
            "group_threshold": 0.8,
            "global_threshold": 0.78,
            "calibration_group_size": 22,
            "note": "",
        }),
        get_coverage_report=MagicMock(return_value={}),
    )
    monkeypatch.setattr(
        "activeraredx.pipeline.EquityAwareAcquisitionSteerer.summarize_steering",
        staticmethod(lambda *_args, **_kwargs: {}),
    )

    result = asyncio.run(pipe.analyze({
        "patient_id": "stage_mock_02",
        "observed_phenotypes": ["HP:0001382"],
    }))

    top_step = result["next_best_steps"][0]
    protocol = result["next_recommended_protocol"]
    assert protocol["recommended_hpo_id"] == top_step["hpo_id"]
    assert protocol["recommendation_type"] == top_step["action_type"]
    assert protocol["expected_information_gain"] == top_step["ig_combined"]


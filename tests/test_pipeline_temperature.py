"""Tests for pipeline temperature scaling load/application."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import torch

from activeraredx.pipeline import ActiveRareDxPipeline, _load_temperature_from_checkpoint


class _ResolverStub:
    def __init__(self):
        self.phenotype_to_idx = {"HP:0001382": 0}
        self.idx_to_phenotype = {0: "HP:0001382"}
        self.disease_to_idx = {"OMIM:100100": 0, "OMIM:200200": 1}
        self.idx_to_disease = {0: "OMIM:100100", 1: "OMIM:200200"}
        self.hpo_category_map = {"HP:0001382": "skeletal"}

    def resolve(self, *_args, **_kwargs):
        return {
            "phenotype_disease_matrix": np.ones((2, 1), dtype=float),
            "disease_profiles": {
                "OMIM:100100": {"HP:0001382": 0.8},
                "OMIM:200200": {"HP:0001382": 0.3},
            },
        }

    def get_name(self, hpo_id):
        return hpo_id


class _VAEStub:
    def __call__(self, obs_emb, obs_val, obs_mask):
        _ = (obs_emb, obs_val, obs_mask)
        logits = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        recon = torch.tensor([[0.6]], dtype=torch.float32)
        return {"disease_logits": logits, "phenotype_recon": recon}


def _build_pipeline(temp: float):
    pipe = ActiveRareDxPipeline.__new__(ActiveRareDxPipeline)
    pipe.config = SimpleNamespace(
        model=SimpleNamespace(lambda_blend=1.0, gnn_out_channels=1, vae_latent_dim=32)
    )
    pipe.device = torch.device("cpu")
    pipe.cost_sensitivity = 0.3
    pipe.vae_temperature = temp
    pipe.phenotype_resolver = _ResolverStub()
    pipe.phenotype_embeddings = torch.tensor([[1.0]], dtype=torch.float32)
    pipe.vae = _VAEStub()
    pipe.deeprare = SimpleNamespace(diagnose=AsyncMock(return_value={
        "differential": [
            {"disease_id": "OMIM:100100", "confidence": 0.8},
            {"disease_id": "OMIM:200200", "confidence": 0.2},
        ]
    }))
    pipe.re_computer = SimpleNamespace(compute=MagicMock(return_value={
        "reconstruction_entropy": 0.2,
        "epistemic_uncertainty": 0.1,
        "aleatoric_uncertainty": 0.1,
        "data_quality_score": 0.8,
        "data_quality_group": "HIGH",
        "interpretation": "ok",
        "per_phenotype_epistemic": np.array([0.1], dtype=float),
    }))
    pipe.action_mapper = SimpleNamespace(
        map_phenotype_to_action=MagicMock(return_value={
            "action_type": "exam",
            "detail": "exam",
            "cost_tier": 1,
        }),
        compute_cost_efficiency=MagicMock(side_effect=lambda ig, _tier, _cs: ig),
    )
    pipe.equity_steerer = SimpleNamespace(steer=MagicMock(side_effect=lambda **kwargs: kwargs["ig_rankings"]))
    pipe.reanalysis = SimpleNamespace(check_reanalysis=MagicMock(return_value={
        "reanalysis_recommended": False,
        "reason": "na",
        "new_associations": [],
    }))
    pipe.wwcmm = SimpleNamespace(generate=MagicMock(return_value={"items": []}))
    pipe.dual_ig = SimpleNamespace(
        alpha=0.6,
        rank_acquisitions=MagicMock(return_value=[{
            "hpo_id": "HP:0001382",
            "ig_combined": 0.4,
            "ig_vae_raw": 0.3,
            "ig_bayesian_raw": 0.1,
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
            "empirical_coverage": 0.9,
            "calibration_gap": 0.0,
            "data_quality_group": "HIGH",
            "group_threshold": 0.8,
            "global_threshold": 0.8,
            "calibration_group_size": 10,
            "note": "",
        }),
        get_coverage_report=MagicMock(return_value={}),
    )
    return pipe


def test_load_temperature_from_checkpoint(tmp_path):
    ckpt = Path(tmp_path)
    with open(ckpt / "temperature_scaling.json", "w") as f:
        json.dump({"temperature": 1.7}, f)
    assert _load_temperature_from_checkpoint(ckpt) == 1.7


def test_load_temperature_fallback_on_invalid(tmp_path):
    ckpt = Path(tmp_path)
    with open(ckpt / "temperature_scaling.json", "w") as f:
        json.dump({"temperature": -3.0}, f)
    assert _load_temperature_from_checkpoint(ckpt) == 1.0


def test_pipeline_temperature_affects_disease_probabilities(monkeypatch):
    monkeypatch.setattr(
        "activeraredx.pipeline.EquityAwareAcquisitionSteerer.summarize_steering",
        staticmethod(lambda *_args, **_kwargs: {}),
    )

    req = {"patient_id": "p1", "observed_phenotypes": ["HP:0001382"]}
    pipe_t1 = _build_pipeline(temp=1.0)
    pipe_t2 = _build_pipeline(temp=2.0)

    result_t1 = asyncio.run(pipe_t1.analyze(req))
    result_t2 = asyncio.run(pipe_t2.analyze(req))

    p1 = result_t1["vae_disease_posteriors"]["OMIM:100100"]
    p2 = result_t2["vae_disease_posteriors"]["OMIM:100100"]
    assert p2 < p1

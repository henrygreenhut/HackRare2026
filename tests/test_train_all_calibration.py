"""Calibration helper tests for training.train_all."""

import json

import torch

from training.train_all import audit_vae_calibration, fit_temperature_scaling


class _StubVAE:
    def eval(self):
        return self

    def __call__(self, obs_emb, obs_val, obs_mask):
        _ = (obs_emb, obs_val, obs_mask)
        return {"disease_logits": torch.tensor([[2.0, 0.5, -0.2]], dtype=torch.float32)}


def test_audit_report_is_json_serializable_with_python_bools():
    vae = _StubVAE()
    cases = [
        {"hpo_terms": ["HP:0000001"], "true_disease_index": 0},
        {"hpo_terms": ["HP:0000001"], "true_disease_index": 1},
    ]
    phenotype_to_idx = {"HP:0000001": 0}
    phenotype_embeddings = torch.randn(1, 8)

    report = audit_vae_calibration(
        vae=vae,
        calibration_cases=cases,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=phenotype_to_idx,
        device=torch.device("cpu"),
    )

    json.dumps(report)
    assert isinstance(report["warning"], bool)
    assert isinstance(report["abort"], bool)


def test_fit_temperature_scaling_returns_expected_fields():
    logits = torch.tensor(
        [
            [3.2, 0.4, -1.0],
            [2.8, 0.2, -0.8],
            [0.1, 1.5, -0.4],
            [-0.3, 2.1, 0.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    report = fit_temperature_scaling(logits, labels)

    assert report["n_cases"] == 4
    assert report["temperature"] > 0
    assert "nll_before" in report and "nll_after" in report
    assert "ece_before" in report and "ece_after" in report
    assert "fit_timestamp" in report

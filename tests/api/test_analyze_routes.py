"""API route tests for analysis, quick mode, and closed-loop step."""

import inspect
from types import SimpleNamespace

from fastapi.testclient import TestClient

from activeraredx.pipeline import ActiveRareDxPipeline
from api.dependencies import get_pipeline
from api.main import app


class _DeepRareHealthStub:
    async def is_live_available(self):
        return True


class _PipelineStub:
    def __init__(self):
        self.models_loaded = True
        self.deeprare = _DeepRareHealthStub()

    async def analyze(self, request):
        _ = request
        return {
            "patient_id": "api_case_01",
            "deeprare_differential": [
                {"disease_id": "OMIM:100100", "disease_name": "A", "confidence": 0.7}
            ],
            "fused_differential": [{"disease_id": "OMIM:100100", "confidence": 0.7, "rank": 1}],
            "vae_disease_posteriors": {"OMIM:100100": 0.7},
            "fusion_metadata": {"lambda_blend": 0.5, "n_deeprare_diseases": 1, "n_vae_diseases": 1},
            "prediction_set": {
                "prediction_set_indices": [0],
                "set_size": 1,
                "coverage_guarantee": 0.9,
                "target_coverage": 0.9,
                "empirical_coverage": 0.88,
                "calibration_gap": 0.02,
                "data_quality_group": "HIGH",
                "group_threshold": 0.8,
                "global_threshold": 0.79,
                "calibration_group_size": 20,
                "note": "ok",
            },
            "diagnostic_entropy": {"current_bits": 0.4, "max_bits": 1.0, "confidence_sufficient": True},
            "next_best_steps": [
                {
                    "rank": 1,
                    "hpo_id": "HP:0001382",
                    "hpo_name": "Joint hypermobility",
                    "ig_combined": 0.4,
                    "ig_vae": 0.3,
                    "ig_bayesian": 0.1,
                    "action_type": "targeted_exam",
                    "action_detail": "Musculoskeletal exam",
                    "cost_tier": 1,
                    "cost_efficiency": 0.3,
                    "equity_adjusted_score": 0.3,
                    "equity_steering_active": False,
                    "equity_category_boost": False,
                }
            ],
            "next_recommended_protocol": {
                "protocol_name": "targeted_exam",
                "recommendation_type": "targeted_exam",
                "recommendation_detail": "Musculoskeletal exam",
                "recommended_hpo_id": "HP:0001382",
                "recommended_hpo_name": "Joint hypermobility",
                "expected_information_gain": 0.4,
                "estimated_cost_tier": 1,
                "estimated_cost_efficiency": 0.3,
                "rationale": "top recommendation",
            },
            "what_would_change_my_mind": {"items": []},
            "equity_audit": {
                "reconstruction_entropy": 0.2,
                "epistemic_uncertainty": 0.1,
                "aleatoric_uncertainty": 0.1,
                "data_quality_score": 0.9,
                "data_quality_group": "HIGH",
                "interpretation": "ok",
                "n_observed": 2,
                "n_categories_observed": 2,
                "n_categories_expected": 2,
                "missing_categories": [],
                "steering_summary": {},
                "conformal_coverage_report": {
                    "groups": {
                        "HIGH": {
                            "empirical_coverage": 0.88,
                            "target_coverage": 0.9,
                            "calibration_gap": 0.02,
                        }
                    }
                },
            },
            "reanalysis": {
                "reanalysis_recommended": False,
                "reason": "recent_test",
                "new_associations": [],
                "days_since_test": 12,
            },
            "model_metadata": {
                "gnn": "g",
                "vae": "v",
                "conformal": "c",
                "ig_blend": "i",
                "equity": "e",
                "deeprare_mock_type": "gnn_cosine",
            },
        }

    async def step(self, current_request, new_phenotype_hpo_id, new_phenotype_present):
        _ = (current_request, new_phenotype_hpo_id, new_phenotype_present)
        base = await self.analyze({})
        base["step_metadata"] = {
            "new_phenotype": "HP:0001519",
            "phenotype_present": True,
            "total_observed": 3,
            "total_negated": 0,
        }
        return base


def _client_with_stub():
    app.dependency_overrides[get_pipeline] = lambda: _PipelineStub()
    return TestClient(app)


def test_step_prerequisite_signature_exists():
    assert hasattr(ActiveRareDxPipeline, "step")
    params = inspect.signature(ActiveRareDxPipeline.step).parameters
    assert "current_request" in params
    assert "new_phenotype_hpo_id" in params
    assert "new_phenotype_present" in params


def test_analyze_route_returns_extended_contract():
    client = _client_with_stub()
    response = client.post("/api/analyze", json={
        "patient_id": "p1",
        "observed_phenotypes": ["HP:0001382"],
    })
    app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert "next_recommended_protocol" in payload
    assert "calibration_gap" in payload["prediction_set"]
    assert payload["model_metadata"]["deeprare_mock_type"] == "gnn_cosine"


def test_quick_route_includes_protocol_and_gap():
    client = _client_with_stub()
    response = client.post("/api/analyze/quick", json={
        "patient_id": "p1",
        "observed_phenotypes": ["HP:0001382"],
    })
    app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert "next_recommended_protocol" in payload
    assert "calibration_gap" in payload
    assert payload["calibration_gap"] == 0.02


def test_step_route_returns_step_metadata():
    client = _client_with_stub()
    response = client.post("/api/step", json={
        "patient_id": "p1",
        "observed_phenotypes": ["HP:0001382", "HP:0000974"],
        "negated_phenotypes": [],
        "new_phenotype_hpo_id": "HP:0001519",
        "new_phenotype_present": True,
    })
    app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert "step_metadata" in payload
    assert payload["step_metadata"]["new_phenotype"] == "HP:0001519"


def test_health_route_uses_pipeline_status(monkeypatch):
    monkeypatch.setattr("api.main.get_pipeline", lambda: _PipelineStub())
    client = _client_with_stub()
    response = client.get("/health")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["models_loaded"] is True
    assert payload["deeprare_available"] is True


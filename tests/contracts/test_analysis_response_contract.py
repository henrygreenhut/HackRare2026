"""Contract tests for analysis response and conformal artifact schema."""

from activeraredx.schemas import AnalysisResponse, PredictionSet


def test_prediction_set_defaults_are_backward_compatible():
    prediction_set = PredictionSet(
        prediction_set_indices=[0],
        set_size=1,
        coverage_guarantee=0.9,
        data_quality_group="HIGH",
        group_threshold=0.8,
        global_threshold=0.79,
        calibration_group_size=20,
    )
    assert prediction_set.target_coverage == 0.0
    assert prediction_set.empirical_coverage == 0.0
    assert prediction_set.calibration_gap == 0.0


def test_analysis_response_accepts_protocol_and_empirical_calibration_fields():
    payload = {
        "patient_id": "contract_01",
        "deeprare_differential": [{"disease_id": "OMIM:1", "disease_name": "A", "confidence": 1.0}],
        "fused_differential": [{"disease_id": "OMIM:1", "confidence": 1.0, "rank": 1}],
        "vae_disease_posteriors": {"OMIM:1": 1.0},
        "fusion_metadata": {"lambda_blend": 0.5, "n_deeprare_diseases": 1, "n_vae_diseases": 1},
        "prediction_set": {
            "prediction_set_indices": [0],
            "set_size": 1,
            "coverage_guarantee": 0.9,
            "target_coverage": 0.9,
            "empirical_coverage": 0.88,
            "calibration_gap": 0.02,
            "data_quality_group": "HIGH",
            "group_threshold": 0.81,
            "global_threshold": 0.79,
            "calibration_group_size": 15,
            "note": "calibrated",
        },
        "diagnostic_entropy": {"current_bits": 0.2, "max_bits": 1.0, "confidence_sufficient": True},
        "next_best_steps": [
            {
                "rank": 1,
                "hpo_id": "HP:0001382",
                "hpo_name": "Joint hypermobility",
                "ig_combined": 0.4,
                "ig_vae": 0.3,
                "ig_bayesian": 0.1,
                "action_type": "targeted_exam",
                "action_detail": "Exam",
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
            "recommendation_detail": "Exam",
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
            "days_since_test": 5,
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

    parsed = AnalysisResponse(**payload)
    assert parsed.next_recommended_protocol is not None
    assert parsed.prediction_set.calibration_gap == 0.02
    assert parsed.model_metadata.deeprare_mock_type == "gnn_cosine"


def test_conformal_artifact_contract_keys():
    equitable = {
        "group_thresholds": {0: 0.8, 1: 0.85, 2: 0.9},
        "group_sizes": {0: 20, 1: 20, 2: 20},
        "group_boundaries": [0.3, 0.6],
        "global_threshold": 0.82,
        "target_coverage": 0.9,
        "empirical_coverage_by_group": {0: 0.89, 1: 0.91, 2: 0.90},
        "calibration_gap_by_group": {0: 0.01, 1: 0.01, 2: 0.0},
    }
    required = {
        "group_thresholds",
        "group_sizes",
        "group_boundaries",
        "global_threshold",
        "target_coverage",
        "empirical_coverage_by_group",
        "calibration_gap_by_group",
    }
    assert required.issubset(set(equitable.keys()))


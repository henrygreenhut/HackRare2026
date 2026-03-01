"""Shared deterministic fixtures for integration and contract tests."""

import pytest


@pytest.fixture
def sample_observed_phenotypes():
    return ["HP:0001382", "HP:0000974", "HP:0001519"]


@pytest.fixture
def sample_patient_request(sample_observed_phenotypes):
    return {
        "patient_id": "patient_fixture_001",
        "observed_phenotypes": list(sample_observed_phenotypes),
        "negated_phenotypes": [],
        "prior_genetic_test": {"type": "exome", "date": "2025-01-01"},
    }


@pytest.fixture
def sample_deeprare_differential():
    return [
        {
            "disease_id": "OMIM:100100",
            "disease_name": "Fixture Syndrome A",
            "confidence": 0.62,
            "matching_phenotypes": ["HP:0001382", "HP:0000974"],
        },
        {
            "disease_id": "OMIM:200200",
            "disease_name": "Fixture Syndrome B",
            "confidence": 0.38,
            "matching_phenotypes": ["HP:0001519"],
        },
    ]


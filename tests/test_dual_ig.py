"""Tests for the Dual Information Gain Engine."""

import numpy as np
import pytest
from activeraredx.models.bayesian_ig import BayesianInformationGainEngine


class TestBayesianIG:
    def setup_method(self):
        self.engine = BayesianInformationGainEngine()

    def test_compute_entropy_uniform(self):
        posterior = {"d1": 0.5, "d2": 0.5}
        h = self.engine.compute_entropy(posterior)
        assert abs(h - 1.0) < 0.01

    def test_compute_entropy_certain(self):
        posterior = {"d1": 1.0, "d2": 0.0}
        h = self.engine.compute_entropy(posterior)
        assert h < 0.01

    def test_compute_posterior(self):
        prior = {"d1": 0.5, "d2": 0.5}
        likelihoods = {
            "d1": {"HP:001": 0.9, "HP:002": 0.1},
            "d2": {"HP:001": 0.1, "HP:002": 0.9},
        }
        posterior = self.engine.compute_disease_posterior(
            prior, likelihoods, observed={"HP:001"}, negated=set()
        )
        assert posterior["d1"] > posterior["d2"]

    def test_compute_ig(self):
        posterior = {"d1": 0.5, "d2": 0.5}
        likelihoods = {
            "d1": {"HP:001": 0.9, "HP:002": 0.1},
            "d2": {"HP:001": 0.1, "HP:002": 0.9},
        }
        ig = self.engine.compute_information_gain(posterior, likelihoods, "HP:001")
        assert ig > 0

    def test_ig_zero_for_uninformative(self):
        posterior = {"d1": 0.5, "d2": 0.5}
        likelihoods = {
            "d1": {"HP:001": 0.5},
            "d2": {"HP:001": 0.5},
        }
        ig = self.engine.compute_information_gain(posterior, likelihoods, "HP:001")
        assert abs(ig) < 0.01

    def test_rank_phenotypes(self):
        posterior = {"d1": 0.5, "d2": 0.5}
        likelihoods = {
            "d1": {"HP:001": 0.9, "HP:002": 0.1, "HP:003": 0.5},
            "d2": {"HP:001": 0.1, "HP:002": 0.9, "HP:003": 0.5},
        }
        ranked = self.engine.rank_all_phenotypes(
            posterior, likelihoods, observed=set(), negated=set(), top_k=3
        )
        assert len(ranked) <= 3
        assert ranked[0]["information_gain"] >= ranked[-1]["information_gain"]

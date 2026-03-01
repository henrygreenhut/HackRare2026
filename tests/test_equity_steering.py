"""Tests for Equity-Aware Acquisition Steering."""

import numpy as np
import pytest
from activeraredx.modules.equity_steering import EquityAwareAcquisitionSteerer


class TestEquitySteering:
    def setup_method(self):
        self.steerer = EquityAwareAcquisitionSteerer()

    def _make_rankings(self, n=5):
        return [
            {
                "hpo_id": f"HP:000{i}",
                "phenotype_index": i,
                "ig_combined": 0.5 - i * 0.1,
                "action": {"cost_tier": i, "action_type": f"test_{i}"},
                "cost_efficiency": 0.5 - i * 0.05,
            }
            for i in range(n)
        ]

    def test_no_steering_sufficient_phenotypes(self):
        rankings = self._make_rankings()
        result = self.steerer.steer(
            rankings, 0.1, np.zeros(5), set(), set(), {}, n_observed=8
        )
        assert all(not r["equity_steering_active"] for r in result)

    def test_steering_active_sparse_phenotypes(self):
        rankings = self._make_rankings()
        result = self.steerer.steer(
            rankings, 0.8, np.ones(5) * 0.3,
            {"HP:cat1"}, {"HP:cat1", "HP:cat2"},
            {f"HP:000{i}": "HP:cat2" for i in range(5)},
            n_observed=2,
        )
        assert all(r["equity_steering_active"] for r in result)

    def test_cost_boost_reranks(self):
        rankings = self._make_rankings()

        result = self.steerer.steer(
            rankings, 0.9, np.ones(5) * 0.5,
            set(), set(), {},
            n_observed=1,
        )
        # With sparse phenotypes, free items should be boosted up
        assert result[0]["action"]["cost_tier"] <= result[-1]["action"]["cost_tier"]

    def test_summarize_no_steering(self):
        rankings = self._make_rankings()
        summary = self.steerer.summarize_steering(rankings, 0.1, n_observed=8)
        assert not summary["active"]

    def test_summarize_with_steering(self):
        rankings = self._make_rankings()
        for r in rankings:
            r["equity_steering_active"] = True
            r["equity_cost_boost"] = True
            r["equity_category_boost"] = False
        summary = self.steerer.summarize_steering(rankings, 0.8, n_observed=2)
        assert summary["active"]
        assert summary["boost_intensity"] > 0

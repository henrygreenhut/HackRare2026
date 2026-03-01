"""Tests for Equitable Conformal Prediction."""

import numpy as np
import pytest
from activeraredx.models.equitable_conformal import EquitableConformalWrapper


class TestEquitableConformal:
    def setup_method(self):
        self.wrapper = EquitableConformalWrapper(alpha=0.10, n_groups=3)

    def test_assign_group(self):
        assert self.wrapper.assign_group(0.1) == 0
        assert self.wrapper.assign_group(0.4) == 1
        assert self.wrapper.assign_group(0.8) == 2

    def test_calibrate(self):
        np.random.seed(42)
        n = 100
        n_diseases = 10

        cal_scores = np.random.dirichlet(np.ones(n_diseases), size=n)
        cal_labels = np.random.randint(0, n_diseases, size=n)
        cal_re = np.random.uniform(0, 1, size=n)

        self.wrapper.calibrate(cal_scores, cal_labels, cal_re)

        assert self.wrapper.global_threshold is not None
        assert len(self.wrapper.group_thresholds) > 0

    def test_predict_set(self):
        self.wrapper.global_threshold = 0.9
        self.wrapper.group_thresholds = {0: 0.8, 1: 0.9, 2: 0.95}
        self.wrapper.group_sizes = {0: 50, 1: 30, 2: 20}

        scores = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
        result = self.wrapper.predict_set(scores, reconstruction_entropy=0.1)

        assert "prediction_set_indices" in result
        assert "set_size" in result
        assert result["data_quality_group"] == "HIGH"
        assert result["set_size"] >= 1

    def test_sparse_patients_get_larger_sets(self):
        self.wrapper.global_threshold = 0.9
        self.wrapper.group_thresholds = {0: 0.7, 1: 0.85, 2: 0.98}
        self.wrapper.group_sizes = {0: 50, 1: 30, 2: 20}

        scores = np.array([0.3, 0.25, 0.2, 0.15, 0.1])

        high_set = self.wrapper.predict_set(scores, 0.1)
        low_set = self.wrapper.predict_set(scores, 0.8)

        assert low_set["set_size"] >= high_set["set_size"]

    def test_coverage_report(self):
        self.wrapper.global_threshold = 0.9
        self.wrapper.group_thresholds = {0: 0.8, 1: 0.9, 2: 0.95}
        self.wrapper.group_sizes = {0: 50, 1: 30, 2: 20}

        report = self.wrapper.get_coverage_report()
        assert "groups" in report
        assert "coverage_target" in report
        assert report["coverage_target"] == 0.9

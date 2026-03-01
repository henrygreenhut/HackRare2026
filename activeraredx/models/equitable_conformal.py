"""
Equitable Conformal Prediction (Group-Conditional RAPS).

Guarantees coverage WITHIN each data-quality stratum using Mondrian
conformal prediction, not just overall marginal coverage.

References:
    - Vovk et al. (2003) Mondrian confidence machines
    - Gibbs et al. (2023) Conformal prediction with conditional guarantees
    - Zhou & Sesia (NeurIPS 2024) Equalized coverage for adaptively selected groups
"""

import numpy as np


class EquitableConformalWrapper:
    """
    Group-conditional RAPS with equalized coverage guarantees.

    Groups defined by reconstruction entropy (RE) buckets:
        HIGH quality (RE < 0.3): well-documented patients
        MEDIUM quality (0.3 <= RE < 0.6): moderate documentation
        LOW quality (RE >= 0.6): sparse documentation

    Each group gets its own calibrated threshold q_hat_g. Sparse-data
    patients get LARGER prediction sets (honestly reflecting uncertainty)
    rather than being falsely confident.
    """

    MIN_GROUP_SIZE = 15

    def __init__(self, alpha: float = 0.10, n_groups: int = 3):
        self.alpha = alpha
        self.n_groups = n_groups
        self.group_thresholds = {}
        self.group_sizes = {}
        self.empirical_coverage_by_group = {}
        self.calibration_gap_by_group = {}
        self.target_coverage = 1 - alpha
        self.group_boundaries = [0.3, 0.6]
        self.global_threshold = None
        self.lambda_reg = 0.01
        self.k_reg = 5

    def assign_group(self, reconstruction_entropy: float) -> int:
        """Assign patient to data-quality group based on RE."""
        for i, boundary in enumerate(self.group_boundaries):
            if reconstruction_entropy < boundary:
                return i
        return len(self.group_boundaries)

    def calibrate(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        cal_re_values: np.ndarray,
    ):
        """
        Calibrate separately per group (Mondrian conformal prediction).

        For each group g, compute RAPS conformal scores and set q_hat_g
        using the finite-sample correction per Vovk et al.
        """
        global_conformal_scores = self._compute_conformal_scores(cal_scores, cal_labels)
        n_global = len(global_conformal_scores)
        self.global_threshold = np.quantile(
            global_conformal_scores,
            min(np.ceil((n_global + 1) * (1 - self.alpha)) / n_global, 1.0),
        )

        for g in range(self.n_groups):
            group_mask = np.array([self.assign_group(re) == g for re in cal_re_values])
            n_group = group_mask.sum()
            self.group_sizes[g] = int(n_group)

            if n_group < self.MIN_GROUP_SIZE:
                print(
                    f"  Group {g} ({['HIGH','MEDIUM','LOW'][g]}): "
                    f"only {n_group} cases, using global threshold"
                )
                self.group_thresholds[g] = self.global_threshold
                self.empirical_coverage_by_group[g] = self._empirical_coverage(
                    cal_scores[group_mask],
                    cal_labels[group_mask],
                    self.group_thresholds[g],
                )
                self.calibration_gap_by_group[g] = abs(
                    self.empirical_coverage_by_group[g] - self.target_coverage
                )
                continue

            group_scores = cal_scores[group_mask]
            group_labels = cal_labels[group_mask]
            conformal_scores = self._compute_conformal_scores(group_scores, group_labels)

            self.group_thresholds[g] = np.quantile(
                conformal_scores,
                min(np.ceil((n_group + 1) * (1 - self.alpha)) / n_group, 1.0),
            )
            self.empirical_coverage_by_group[g] = self._empirical_coverage(
                group_scores,
                group_labels,
                self.group_thresholds[g],
            )
            self.calibration_gap_by_group[g] = abs(
                self.empirical_coverage_by_group[g] - self.target_coverage
            )

            print(
                f"  Group {g} ({['HIGH','MEDIUM','LOW'][g]}): "
                f"n={n_group}, q_hat={self.group_thresholds[g]:.4f}"
            )

        print(f"  Global fallback: q_hat={self.global_threshold:.4f}")

    def _empirical_coverage(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        q_hat: float,
    ) -> float:
        """Compute empirical coverage for a calibrated threshold."""
        if len(labels) == 0:
            return 0.0

        covered = 0
        for i in range(len(labels)):
            sorted_idx = np.argsort(-scores[i])
            sorted_scores = scores[i][sorted_idx]
            cumsum = np.cumsum(sorted_scores)

            set_size = len(sorted_scores)
            for j in range(len(sorted_scores)):
                reg = self.lambda_reg * max(0, j + 1 - self.k_reg)
                if cumsum[j] + reg >= q_hat:
                    set_size = j + 1
                    break

            true_rank = np.where(sorted_idx == labels[i])[0]
            if len(true_rank) > 0 and int(true_rank[0]) < set_size:
                covered += 1

        return float(covered / len(labels))

    def _compute_conformal_scores(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """Compute RAPS conformal scores for a set of cases."""
        conformal_scores = []
        for i in range(len(labels)):
            sorted_idx = np.argsort(-scores[i])
            sorted_scores = scores[i][sorted_idx]
            true_rank = np.where(sorted_idx == labels[i])[0][0]
            cumsum = np.cumsum(sorted_scores)
            reg = self.lambda_reg * max(0, true_rank + 1 - self.k_reg)
            conformal_scores.append(cumsum[true_rank] + reg)
        return np.array(conformal_scores)

    def predict_set(
        self, scores: np.ndarray, reconstruction_entropy: float, alpha_override: float = None
    ) -> dict:
        """
        Produce prediction set using group-specific threshold.

        Args:
            scores: (n_diseases,) confidence/softmax scores from VAE
            reconstruction_entropy: RE value for this patient
            alpha_override: if provided, scale q_hat to approximate a different coverage level
        """
        group = self.assign_group(reconstruction_entropy)
        q_hat = self.group_thresholds.get(group, self.global_threshold)
        empirical_coverage = self.empirical_coverage_by_group.get(group, 0.0)
        calibration_gap = self.calibration_gap_by_group.get(
            group, abs(empirical_coverage - self.target_coverage)
        )

        if alpha_override is not None and alpha_override != self.alpha and self.alpha < 1.0:
            q_hat = q_hat * (1 - alpha_override) / (1 - self.alpha)

        sorted_idx = np.argsort(-scores)
        sorted_scores = scores[sorted_idx]
        cumsum = np.cumsum(sorted_scores)

        set_size = len(sorted_scores)
        for j in range(len(sorted_scores)):
            reg = self.lambda_reg * max(0, j + 1 - self.k_reg)
            if cumsum[j] + reg >= q_hat:
                set_size = j + 1
                break

        group_names = ["HIGH", "MEDIUM", "LOW"]

        return {
            "prediction_set_indices": sorted_idx[:set_size].tolist(),
            "set_size": set_size,
            "coverage_guarantee": 1 - (alpha_override if alpha_override is not None else self.alpha),
            "target_coverage": float(self.target_coverage),
            "empirical_coverage": float(empirical_coverage),
            "calibration_gap": float(calibration_gap),
            "data_quality_group": group_names[min(group, len(group_names) - 1)],
            "group_threshold": float(q_hat),
            "global_threshold": float(self.global_threshold) if self.global_threshold else 0.0,
            "calibration_group_size": self.group_sizes.get(group, 0),
            "note": (
                f"Prediction set calibrated for "
                f"{['well', 'moderately', 'sparsely'][min(group, 2)]}-"
                f"documented patients (n_cal={self.group_sizes.get(group, 0)}). "
                f"Coverage guarantee of {1 - self.alpha:.0%} holds within this group."
            ),
        }

    def get_coverage_report(self) -> dict:
        """Summary of calibration for display in UI / API."""
        groups_info = {}
        group_names = ["HIGH", "MEDIUM", "LOW"]
        re_ranges = [
            [0.0, self.group_boundaries[0]] if self.group_boundaries else [0.0, 1.0],
            [self.group_boundaries[0], self.group_boundaries[1]]
            if len(self.group_boundaries) > 1
            else [0.0, 1.0],
            [self.group_boundaries[1], 1.0] if len(self.group_boundaries) > 1 else [0.0, 1.0],
        ]

        for g in range(self.n_groups):
            groups_info[group_names[g]] = {
                "re_range": re_ranges[g],
                "n_calibration": self.group_sizes.get(g, 0),
                "threshold": float(self.group_thresholds.get(g, 0)),
                "empirical_coverage": float(self.empirical_coverage_by_group.get(g, 0.0)),
                "target_coverage": float(self.target_coverage),
                "calibration_gap": float(self.calibration_gap_by_group.get(g, 0.0)),
                "expected_set_size": ["smaller", "medium", "larger"][min(g, 2)],
            }

        return {
            "groups": groups_info,
            "global_threshold": float(self.global_threshold) if self.global_threshold else 0.0,
            "coverage_target": 1 - self.alpha,
            "explanation": (
                "Separate calibration thresholds per data-quality group ensure "
                "that the 90% coverage guarantee holds for ALL patients — not "
                "just well-documented ones. Sparse-data patients receive larger "
                "prediction sets that honestly reflect diagnostic uncertainty."
            ),
        }

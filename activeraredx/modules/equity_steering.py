"""
Equity-Aware Acquisition Steering (Equity Layer 3).

When reconstruction entropy is high, modifies the IG ranking to prioritize
assessments the patient can actually act on. The system doesn't just flag
inequity — it prescribes a path to resolve it with available resources.
"""

import numpy as np
from typing import Dict, List, Set


class EquityAwareAcquisitionSteerer:
    """
    When documentation is sparse (few observed phenotypes), re-rank
    recommendations to prioritize:
        1. FREE assessments (history, physical exam) over expensive tests
        2. Phenotypes from MISSING body-system categories
        3. Phenotypes that reduce EPISTEMIC uncertainty specifically

    Steering intensity scales with documentation sparsity: a patient with
    3 phenotypes gets light steering, 1 phenotype gets aggressive steering.
    """

    STEERING_THRESHOLD = 5

    def steer(
        self,
        ig_rankings: List[Dict],
        reconstruction_entropy: float,
        epistemic_per_phenotype: np.ndarray,
        observed_categories: Set[str],
        all_expected_categories: Set[str],
        hpo_category_map: Dict[str, str],
        base_cost_sensitivity: float = 0.3,
        n_observed: int = 0,
    ) -> List[Dict]:
        """
        Re-weight IG rankings when equity concerns are detected.

        Args:
            ig_rankings: list of dicts with hpo_id, ig_combined, action
            reconstruction_entropy: overall RE for this patient
            epistemic_per_phenotype: (n_phenotypes,) epistemic uncertainty
            observed_categories: HPO top-level categories already assessed
            all_expected_categories: categories expected given the differential
            hpo_category_map: {hpo_id: top_level_category_id}
            base_cost_sensitivity: default cost weight (before equity adjustment)
            n_observed: number of observed phenotypes for this patient
        """
        if n_observed >= self.STEERING_THRESHOLD:
            for item in ig_rankings:
                item["equity_adjusted_score"] = item.get(
                    "cost_efficiency", item.get("ig_combined", 0)
                )
                item["equity_steering_active"] = False
                item["equity_category_boost"] = False
                item["equity_cost_boost"] = False
            return ig_rankings

        equity_boost = min(
            (self.STEERING_THRESHOLD - n_observed) / self.STEERING_THRESHOLD,
            1.0,
        )

        missing_categories = all_expected_categories - observed_categories

        for item in ig_rankings:
            hpo_id = item.get("hpo_id", "")
            pheno_idx = item.get("phenotype_index", 0)
            action = item.get("action", {})
            cost_tier = action.get("cost_tier", 0) if isinstance(action, dict) else 0

            adjusted_cost_weight = base_cost_sensitivity + 0.5 * equity_boost
            cost_penalty = cost_tier / 5.0
            base_score = (
                (1 - adjusted_cost_weight) * item.get("ig_combined", 0)
                + adjusted_cost_weight * (1 - cost_penalty)
            )
            item["equity_cost_boost"] = adjusted_cost_weight > base_cost_sensitivity + 0.05

            pheno_category = hpo_category_map.get(hpo_id, "unknown")
            if pheno_category in missing_categories:
                category_multiplier = 1.0 + 0.5 * equity_boost
                base_score *= category_multiplier
                item["equity_category_boost"] = True
                item["boosted_category"] = pheno_category
            else:
                item["equity_category_boost"] = False

            if pheno_idx < len(epistemic_per_phenotype):
                epistemic_val = float(epistemic_per_phenotype[pheno_idx])
                base_score += 0.3 * equity_boost * epistemic_val

            item["equity_adjusted_score"] = base_score
            item["equity_steering_active"] = True
            item["equity_boost_intensity"] = equity_boost

        ig_rankings.sort(key=lambda x: x["equity_adjusted_score"], reverse=True)
        return ig_rankings

    @staticmethod
    def summarize_steering(
        ig_rankings: List[Dict],
        reconstruction_entropy: float,
        n_observed: int = 0,
    ) -> Dict:
        """Generate a human-readable summary of equity steering effects."""
        if n_observed >= EquityAwareAcquisitionSteerer.STEERING_THRESHOLD:
            return {
                "active": False,
                "summary": "Phenotype documentation is sufficient. No equity adjustment needed.",
            }

        n_cost_boosted = sum(1 for r in ig_rankings[:5] if r.get("equity_cost_boost"))
        n_category_boosted = sum(
            1 for r in ig_rankings[:5] if r.get("equity_category_boost")
        )
        free_in_top3 = sum(
            1
            for r in ig_rankings[:3]
            if isinstance(r.get("action"), dict)
            and r["action"].get("cost_tier", 99) == 0
        )

        boosted_categories = list(
            set(
                r.get("boosted_category", "")
                for r in ig_rankings[:5]
                if r.get("equity_category_boost")
            )
        )

        threshold = EquityAwareAcquisitionSteerer.STEERING_THRESHOLD
        intensity = min((threshold - n_observed) / threshold, 1.0)

        return {
            "active": True,
            "n_observed": n_observed,
            "boost_intensity": intensity,
            "free_assessments_in_top_3": free_in_top3,
            "cost_boosted_in_top_5": n_cost_boosted,
            "category_boosted_in_top_5": n_category_boosted,
            "category_gaps_addressed": boosted_categories,
            "summary": (
                f"Equity steering active (intensity: {intensity:.0%}). "
                f"{free_in_top3}/3 top recommendations are free assessments."
                + (
                    f" Prioritizing assessment of unexamined body systems: "
                    f"{', '.join(boosted_categories)}."
                    if boosted_categories
                    else ""
                )
            ),
        }

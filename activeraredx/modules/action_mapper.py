"""
Action Mapper.

Maps HPO phenotype terms to clinical actions via ontology category
traversal. Ranks actions by cost/invasiveness tiers.
"""

from typing import Dict, Optional

ACTION_CATEGORY_MAP = {
    "HP:0000707": {
        "action_type": "Neurological exam",
        "detail": "Assess cranial nerves, reflexes, coordination, gait",
        "cost_tier": 0,
    },
    "HP:0000152": {
        "action_type": "Head/neck exam",
        "detail": "Inspect facial features, head circumference, neck palpation",
        "cost_tier": 0,
    },
    "HP:0001626": {
        "action_type": "Cardiac assessment",
        "detail": "Echocardiogram or cardiac MRI",
        "cost_tier": 3,
    },
    "HP:0002086": {
        "action_type": "Pulmonary function test",
        "detail": "Spirometry, chest X-ray",
        "cost_tier": 2,
    },
    "HP:0001871": {
        "action_type": "Blood panel",
        "detail": "CBC with differential, peripheral smear",
        "cost_tier": 1,
    },
    "HP:0000818": {
        "action_type": "Endocrine panel",
        "detail": "Thyroid function, cortisol, growth hormone",
        "cost_tier": 2,
    },
    "HP:0001939": {
        "action_type": "Metabolic screen",
        "detail": "Urine organic acids, plasma amino acids",
        "cost_tier": 2,
    },
    "HP:0000119": {
        "action_type": "Renal assessment",
        "detail": "Urinalysis, renal ultrasound, BMP",
        "cost_tier": 2,
    },
    "HP:0003549": {
        "action_type": "Connective tissue exam",
        "detail": "Beighton score, skin elasticity, arm span measurement",
        "cost_tier": 0,
    },
    "HP:0001574": {
        "action_type": "Dermatological exam",
        "detail": "Skin biopsy or Wood's lamp",
        "cost_tier": 1,
    },
    "HP:0000924": {
        "action_type": "Skeletal survey",
        "detail": "X-ray series of long bones and spine",
        "cost_tier": 2,
    },
    "HP:0003011": {
        "action_type": "Musculoskeletal exam",
        "detail": "Assess muscle tone, strength, joint range of motion",
        "cost_tier": 0,
    },
    "HP:0001507": {
        "action_type": "Growth assessment",
        "detail": "Plot height/weight on growth charts, bone age X-ray",
        "cost_tier": 0,
    },
    "HP:0000478": {
        "action_type": "Ophthalmology exam",
        "detail": "Slit-lamp exam, fundoscopy, visual acuity",
        "cost_tier": 1,
    },
    "HP:0000598": {
        "action_type": "Audiometry",
        "detail": "Pure tone audiogram, tympanometry",
        "cost_tier": 1,
    },
    "HP:0025031": {
        "action_type": "GI assessment",
        "detail": "Abdominal ultrasound, liver function tests",
        "cost_tier": 2,
    },
    "HP:0002664": {
        "action_type": "Tumor screening",
        "detail": "Imaging per tumor type, biopsy if indicated",
        "cost_tier": 4,
    },
    "HP:0001197": {
        "action_type": "Birth history review",
        "detail": "Review prenatal records, birth measurements",
        "cost_tier": 0,
    },
}

COST_TIER_LABELS = {
    0: "Free (history/exam)",
    1: "Low ($, basic lab/exam)",
    2: "Medium ($$, imaging/panel)",
    3: "High ($$$, specialist imaging)",
    4: "Very high ($$$$, biopsy/genetic test)",
    5: "Extreme ($$$$$, WGS/WES)",
}

GENETIC_TEST_ACTION = {
    "action_type": "Genetic testing",
    "detail": "Targeted gene panel, WES, or WGS",
    "cost_tier": 5,
}

FAMILY_HISTORY_ACTION = {
    "action_type": "Family history",
    "detail": "Three-generation pedigree with targeted questions",
    "cost_tier": 0,
}


class ActionMapper:
    """
    Maps HPO phenotype terms to clinical actions via ontology category.

    Uses the HPO ontology hierarchy to determine which body system a
    phenotype belongs to, then maps to the appropriate clinical action.
    """

    def __init__(self, hpo_obo_path: Optional[str] = None):
        self.hpo_graph = None
        self.hpo_category_map: Dict[str, str] = {}

        if hpo_obo_path:
            try:
                import obonet
                import networkx as nx

                self.hpo_graph = obonet.read_obo(hpo_obo_path)
                self._build_category_map(nx)
            except Exception:
                pass

    def _build_category_map(self, nx):
        """Map each HPO term to its top-level category."""
        for hpo_id in self.hpo_graph.nodes():
            if not hpo_id.startswith("HP:"):
                continue
            try:
                ancestors = nx.ancestors(self.hpo_graph, hpo_id)
            except nx.NetworkXError:
                continue

            for cat_id in ACTION_CATEGORY_MAP:
                if cat_id in ancestors or cat_id == hpo_id:
                    self.hpo_category_map[hpo_id] = cat_id
                    break

    def map_phenotype_to_action(self, hpo_id: str) -> dict:
        """
        Map an HPO phenotype to a clinical action with cost tier.

        Falls back to generic exam if category not found.
        """
        category = self.hpo_category_map.get(hpo_id)

        if category and category in ACTION_CATEGORY_MAP:
            action = ACTION_CATEGORY_MAP[category].copy()
        else:
            action = {
                "action_type": "Clinical assessment",
                "detail": f"Assess for {hpo_id}",
                "cost_tier": 1,
            }

        action["hpo_category"] = category
        action["cost_label"] = COST_TIER_LABELS.get(action["cost_tier"], "Unknown")
        return action

    def get_cost_tier(self, hpo_id: str) -> int:
        """Get just the cost tier for a phenotype."""
        action = self.map_phenotype_to_action(hpo_id)
        return action["cost_tier"]

    def compute_cost_efficiency(
        self,
        ig_score: float,
        cost_tier: int,
        cost_sensitivity: float = 0.3,
    ) -> float:
        """
        Compute cost-efficiency score blending IG and cost.

        cost_efficiency = (1 - alpha) * IG + alpha * (1 - cost/5)
        """
        cost_penalty = cost_tier / 5.0
        return (1 - cost_sensitivity) * ig_score + cost_sensitivity * (1 - cost_penalty)

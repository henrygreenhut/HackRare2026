"""
Phenotype Profile Resolver.

Loads HPO annotations, resolves disease IDs to phenotype profiles with
frequencies, and manages HPO category mappings for the action mapper
and equity steering.
"""

import obonet
import pandas as pd
from typing import Dict, Set, Optional
from pathlib import Path

FREQUENCY_MAP = {
    "HP:0040280": 1.00,   # Obligate (100%)
    "HP:0040281": 0.90,   # Very frequent (80-99%)
    "HP:0040282": 0.55,   # Frequent (30-79%)
    "HP:0040283": 0.17,   # Occasional (5-29%)
    "HP:0040284": 0.025,  # Very rare (1-4%)
    "HP:0040285": 0.00,   # Excluded (0%)
}

HPO_TOP_LEVEL_CATEGORIES = {
    "HP:0000707": "Nervous system",
    "HP:0000152": "Head and neck",
    "HP:0001626": "Cardiovascular",
    "HP:0002086": "Respiratory",
    "HP:0001871": "Blood and immune",
    "HP:0000818": "Endocrine",
    "HP:0001939": "Metabolism",
    "HP:0000119": "Genitourinary",
    "HP:0003549": "Connective tissue",
    "HP:0001574": "Integument",
    "HP:0000924": "Skeletal",
    "HP:0003011": "Musculature",
    "HP:0001507": "Growth",
    "HP:0000478": "Eye",
    "HP:0000598": "Ear",
    "HP:0025031": "Digestive",
    "HP:0002664": "Neoplasm",
    "HP:0001197": "Prenatal and birth",
}


def parse_frequency(freq_str: str) -> float:
    """Parse HPOA frequency field to float probability."""
    if not freq_str or freq_str == "" or pd.isna(freq_str):
        return 0.50
    freq_str = str(freq_str).strip()
    if freq_str in FREQUENCY_MAP:
        return FREQUENCY_MAP[freq_str]
    if "/" in freq_str:
        try:
            num, den = freq_str.split("/")
            return float(num) / float(den)
        except (ValueError, ZeroDivisionError):
            return 0.50
    if "%" in freq_str:
        try:
            return float(freq_str.replace("%", "")) / 100.0
        except ValueError:
            return 0.50
    return 0.50


class PhenotypeProfileResolver:
    """
    Resolves disease IDs to phenotype profiles, manages HPO category
    mappings, and provides the disease-phenotype frequency matrix.
    """

    def __init__(
        self,
        hpoa_path: str,
        orphanet_xref_path: Optional[str] = None,
        hpo_obo_path: Optional[str] = None,
    ):
        self.hpoa = self._load_hpoa(hpoa_path)
        self.disease_phenotype_map = self._build_disease_phenotype_map()

        self.hpo_graph = None
        self.hpo_names = {}
        self.hpo_category_map = {}
        if hpo_obo_path and Path(hpo_obo_path).exists():
            self.hpo_graph = obonet.read_obo(hpo_obo_path)
            self.hpo_names = {
                node: data.get("name", node)
                for node, data in self.hpo_graph.nodes(data=True)
            }
            self._build_category_map()

        self.orphanet_to_omim = {}
        if orphanet_xref_path and Path(orphanet_xref_path).exists():
            self._load_orphanet_xref(orphanet_xref_path)

        all_phenotypes = set()
        for phenos in self.disease_phenotype_map.values():
            all_phenotypes.update(phenos.keys())
        self.all_phenotypes = sorted(all_phenotypes)
        self.phenotype_to_idx = {p: i for i, p in enumerate(self.all_phenotypes)}
        self.idx_to_phenotype = {i: p for p, i in self.phenotype_to_idx.items()}
        self.n_phenotypes = len(self.all_phenotypes)

        all_diseases = sorted(self.disease_phenotype_map.keys())
        self.disease_to_idx = {d: i for i, d in enumerate(all_diseases)}
        self.idx_to_disease = {i: d for d, i in self.disease_to_idx.items()}
        self.n_diseases = len(all_diseases)

    def _load_hpoa(self, path: str) -> pd.DataFrame:
        """Load phenotype.hpoa, filtering for phenotypic abnormalities."""
        df = pd.read_csv(path, sep="\t", comment="#")
        if "aspect" in df.columns:
            df = df[df["aspect"] == "P"]
        if "qualifier" in df.columns:
            df = df[df["qualifier"] != "NOT"]
        return df

    def _build_disease_phenotype_map(self) -> Dict[str, Dict[str, float]]:
        """Build {disease_id: {hpo_id: frequency}} from HPOA."""
        dpm = {}
        for _, row in self.hpoa.iterrows():
            disease_id = str(row.get("database_id", row.get("DatabaseID", "")))
            hpo_id = str(row.get("hpo_id", row.get("HPO_ID", "")))
            freq = parse_frequency(row.get("frequency", row.get("Frequency", "")))

            if not disease_id or not hpo_id:
                continue

            if disease_id not in dpm:
                dpm[disease_id] = {}
            dpm[disease_id][hpo_id] = freq
        return dpm

    def _build_category_map(self):
        """Map each HPO term to its top-level category via ontology traversal.

        obonet edges go child -> parent (following is_a), so in the directed
        graph nx.ancestors(G, cat_id) gives all ontological descendants of
        cat_id (all terms that eventually IS-A cat_id). Iterating over the 18
        top-level categories is O(18 * n) instead of O(n^2).
        """
        import networkx as nx

        for cat_id in HPO_TOP_LEVEL_CATEGORIES:
            self.hpo_category_map[cat_id] = cat_id
            try:
                ontological_descendants = nx.ancestors(self.hpo_graph, cat_id)
            except nx.NetworkXError:
                continue
            for hpo_id in ontological_descendants:
                if hpo_id.startswith("HP:") and hpo_id not in self.hpo_category_map:
                    self.hpo_category_map[hpo_id] = cat_id

    def _load_orphanet_xref(self, path: str):
        """Load Orphanet cross-reference XML for OMIM<->Orphanet mapping."""
        try:
            from lxml import etree

            tree = etree.parse(path)
            for disorder in tree.iter("Disorder"):
                orpha_code = disorder.findtext("OrphaCode")
                if orpha_code:
                    orpha_id = f"ORPHA:{orpha_code}"
                    for xref in disorder.iter("ExternalReference"):
                        source = xref.findtext("Source")
                        ref = xref.findtext("Reference")
                        if source == "OMIM" and ref:
                            self.orphanet_to_omim[orpha_id] = f"OMIM:{ref}"
        except Exception:
            pass

    def get_profile(self, disease_id: str) -> Dict[str, float]:
        """Get phenotype profile for a disease ID."""
        profile = self.disease_phenotype_map.get(disease_id, {})
        if not profile and disease_id in self.orphanet_to_omim:
            profile = self.disease_phenotype_map.get(self.orphanet_to_omim[disease_id], {})
        return profile

    def get_name(self, hpo_id: str) -> str:
        """Get human-readable name for an HPO term."""
        return self.hpo_names.get(hpo_id, hpo_id)

    def resolve(
        self,
        differential: list,
        observed: Set[str],
        negated: Set[str],
    ) -> dict:
        """
        Resolve phenotype profiles for all diseases in the differential.

        Returns dict with disease_profiles and phenotype_disease_matrix.
        """
        disease_profiles = {}
        phenotype_disease_matrix = {}

        for disease in differential:
            disease_id = disease["disease_id"]
            profile = self.get_profile(disease_id)
            disease_profiles[disease_id] = profile
            phenotype_disease_matrix[disease_id] = profile

        return {
            "disease_profiles": disease_profiles,
            "phenotype_disease_matrix": phenotype_disease_matrix,
            "observed": observed,
            "negated": negated,
        }

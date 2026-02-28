"""
Orphanet Data Loader.

Parses Orphanet XML files for disease annotations and cross-references.
"""

from typing import Dict, List, Optional
from pathlib import Path


class OrphanetLoader:
    """Load and parse Orphanet data files."""

    def __init__(
        self,
        product4_path: Optional[str] = None,
        product1_path: Optional[str] = None,
    ):
        self.disease_phenotypes: Dict[str, List[dict]] = {}
        self.orphanet_to_omim: Dict[str, str] = {}
        self.omim_to_orphanet: Dict[str, str] = {}
        self.disease_names: Dict[str, str] = {}

        if product4_path and Path(product4_path).exists():
            self._load_product4(product4_path)
        if product1_path and Path(product1_path).exists():
            self._load_product1(product1_path)

    def _load_product4(self, path: str):
        """Load Orphanet disease-phenotype annotations (en_product4.xml)."""
        try:
            from lxml import etree

            tree = etree.parse(path)
            for disorder in tree.iter("Disorder"):
                orpha_code = disorder.findtext("OrphaCode")
                name = disorder.findtext("Name")
                if not orpha_code:
                    continue

                orpha_id = f"ORPHA:{orpha_code}"
                self.disease_names[orpha_id] = name or orpha_id

                phenotypes = []
                for assoc in disorder.iter("HPODisorderAssociation"):
                    hpo_elem = assoc.find("HPO")
                    if hpo_elem is not None:
                        hpo_id = hpo_elem.findtext("HPOId")
                        hpo_term = hpo_elem.findtext("HPOTerm")
                        freq_elem = assoc.find("HPOFrequency")
                        freq_id = ""
                        if freq_elem is not None:
                            freq_id = freq_elem.findtext("HPOId") or ""

                        if hpo_id:
                            phenotypes.append({
                                "hpo_id": hpo_id,
                                "hpo_term": hpo_term or hpo_id,
                                "frequency_hpo_id": freq_id,
                            })

                self.disease_phenotypes[orpha_id] = phenotypes
        except Exception:
            pass

    def _load_product1(self, path: str):
        """Load Orphanet cross-references (en_product1.xml)."""
        try:
            from lxml import etree

            tree = etree.parse(path)
            for disorder in tree.iter("Disorder"):
                orpha_code = disorder.findtext("OrphaCode")
                if not orpha_code:
                    continue
                orpha_id = f"ORPHA:{orpha_code}"

                for xref in disorder.iter("ExternalReference"):
                    source = xref.findtext("Source")
                    ref = xref.findtext("Reference")
                    if source == "OMIM" and ref:
                        omim_id = f"OMIM:{ref}"
                        self.orphanet_to_omim[orpha_id] = omim_id
                        self.omim_to_orphanet[omim_id] = orpha_id
        except Exception:
            pass

    def get_phenotypes(self, orpha_id: str) -> List[dict]:
        """Get phenotype annotations for an Orphanet disease."""
        return self.disease_phenotypes.get(orpha_id, [])

    def get_omim_id(self, orpha_id: str) -> Optional[str]:
        """Convert Orphanet ID to OMIM ID."""
        return self.orphanet_to_omim.get(orpha_id)

    def get_orphanet_id(self, omim_id: str) -> Optional[str]:
        """Convert OMIM ID to Orphanet ID."""
        return self.omim_to_orphanet.get(omim_id)

    def get_disease_name(self, orpha_id: str) -> str:
        """Get the disease name for an Orphanet ID."""
        return self.disease_names.get(orpha_id, orpha_id)

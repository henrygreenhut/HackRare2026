"""
HPO Ontology Loader.

Utilities for loading and querying the Human Phenotype Ontology (HPO)
from hp.obo files.
"""

import obonet
import networkx as nx
from typing import List, Set, Optional, Dict
from pathlib import Path


class HPOLoader:
    """Load and query the HPO ontology graph."""

    def __init__(self, obo_path: str):
        self.graph = obonet.read_obo(obo_path)
        self.id_to_name = {
            node: data.get("name", node)
            for node, data in self.graph.nodes(data=True)
        }
        self.name_to_id = {v: k for k, v in self.id_to_name.items()}

    def get_name(self, hpo_id: str) -> str:
        """Get human-readable name for an HPO term."""
        return self.id_to_name.get(hpo_id, hpo_id)

    def get_ancestors(self, hpo_id: str) -> Set[str]:
        """Get all ancestor terms (transitive is_a closure)."""
        try:
            return nx.ancestors(self.graph, hpo_id)
        except nx.NetworkXError:
            return set()

    def get_descendants(self, hpo_id: str) -> Set[str]:
        """Get all descendant terms."""
        try:
            return nx.descendants(self.graph, hpo_id)
        except nx.NetworkXError:
            return set()

    def get_children(self, hpo_id: str) -> Set[str]:
        """Get direct children of a term."""
        try:
            return set(self.graph.predecessors(hpo_id))
        except nx.NetworkXError:
            return set()

    def get_parents(self, hpo_id: str) -> Set[str]:
        """Get direct parents of a term."""
        try:
            return set(self.graph.successors(hpo_id))
        except nx.NetworkXError:
            return set()

    def is_descendant_of(self, child: str, parent: str) -> bool:
        """Check if child is a descendant of parent in the HPO hierarchy."""
        ancestors = self.get_ancestors(child)
        return parent in ancestors

    def propagate_to_ancestors(self, hpo_ids: List[str]) -> Set[str]:
        """Propagate a set of HPO terms to include all ancestors."""
        all_terms = set(hpo_ids)
        for hpo_id in hpo_ids:
            all_terms.update(self.get_ancestors(hpo_id))
        return all_terms

    def get_top_level_category(self, hpo_id: str) -> Optional[str]:
        """Get the top-level HPO category for a phenotype term."""
        top_level = {
            "HP:0000707", "HP:0000152", "HP:0001626", "HP:0002086",
            "HP:0001871", "HP:0000818", "HP:0001939", "HP:0000119",
            "HP:0003549", "HP:0001574", "HP:0000924", "HP:0003011",
            "HP:0001507", "HP:0000478", "HP:0000598", "HP:0025031",
            "HP:0002664", "HP:0001197",
        }
        if hpo_id in top_level:
            return hpo_id
        ancestors = self.get_ancestors(hpo_id)
        for cat in top_level:
            if cat in ancestors:
                return cat
        return None

    def get_all_phenotype_ids(self) -> List[str]:
        """Get all HPO IDs that are phenotypic abnormalities."""
        root = "HP:0000118"
        if root in self.graph:
            descendants = self.get_descendants(root)
            descendants.add(root)
            return sorted(descendants)
        return sorted(n for n in self.graph.nodes() if n.startswith("HP:"))

    def get_node_count(self) -> int:
        return self.graph.number_of_nodes()

    def get_edge_count(self) -> int:
        return self.graph.number_of_edges()

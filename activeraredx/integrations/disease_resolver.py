"""
Disease Name Resolver.

Maps free-text disease names from DeepRare's output to OMIM/ORPHA IDs
using the HPOA database's disease_name -> disease_id mappings.
"""

from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from activeraredx.modules.phenotype_resolver import PhenotypeProfileResolver


class DiseaseNameResolver:
    """
    Resolves disease names to structured IDs (OMIM/ORPHA) via cascading
    matching strategies against the HPOA database.
    """

    def __init__(self, resolver: Optional["PhenotypeProfileResolver"] = None):
        self._name_to_id: Dict[str, str] = {}
        self._name_lower_to_id: Dict[str, str] = {}
        if resolver is not None:
            self._build_lookup(resolver)

    def _build_lookup(self, resolver: "PhenotypeProfileResolver") -> None:
        """Build reverse lookup from HPOA disease names -> disease IDs."""
        if not hasattr(resolver, "hpoa") or resolver.hpoa is None:
            return
        df = resolver.hpoa
        name_col = "disease_name" if "disease_name" in df.columns else "DiseaseName"
        id_col = "database_id" if "database_id" in df.columns else "DatabaseID"
        if name_col not in df.columns or id_col not in df.columns:
            return

        for _, row in df[[id_col, name_col]].drop_duplicates().iterrows():
            name = str(row[name_col]).strip()
            disease_id = str(row[id_col]).strip()
            if name and disease_id:
                self._name_to_id[name] = disease_id
                self._name_lower_to_id[name.lower()] = disease_id

    def resolve(self, disease_name: str) -> str:
        """
        Resolve a disease name to a structured ID.

        Cascade:
          1. Exact match
          2. Case-insensitive match
          3. Substring match (disease_name contained in known name or vice versa)
          4. Fallback to UNRESOLVED:<name>
        """
        # 1. Exact
        if disease_name in self._name_to_id:
            return self._name_to_id[disease_name]

        # 2. Case-insensitive
        lower = disease_name.lower()
        if lower in self._name_lower_to_id:
            return self._name_lower_to_id[lower]

        # 3. Substring (query contained in known name, or known name in query)
        for known_lower, disease_id in self._name_lower_to_id.items():
            if lower in known_lower or known_lower in lower:
                return disease_id

        # 4. Fallback
        return f"UNRESOLVED:{disease_name}"

    def resolve_all(self, diseases: list) -> list:
        """
        Resolve disease IDs for a list of parsed disease dicts.

        Each dict must have a ``name`` key. Adds ``disease_id`` in-place.
        """
        for d in diseases:
            d["disease_id"] = self.resolve(d["name"])
        return diseases

"""
OMIM Data Loader.

Parses OMIM genemap2.txt for gene-disease associations.
"""

import pandas as pd
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime


class OMIMLoader:
    """Load and parse OMIM gene map data."""

    def __init__(self, genemap_path: Optional[str] = None):
        self.gene_disease_map: Dict[str, List[dict]] = {}
        self.disease_gene_map: Dict[str, List[str]] = {}
        self.gene_disease_dates: Dict[str, datetime] = {}

        if genemap_path and Path(genemap_path).exists():
            self._load_genemap(genemap_path)

    def _load_genemap(self, path: str):
        """Parse OMIM genemap2.txt."""
        try:
            with open(path) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    fields = line.strip().split("\t")
                    if len(fields) < 13:
                        continue

                    gene_symbol = fields[8] if len(fields) > 8 else ""
                    phenotypes_field = fields[12] if len(fields) > 12 else ""
                    date_field = fields[5] if len(fields) > 5 else ""

                    if not gene_symbol or not phenotypes_field:
                        continue

                    try:
                        assoc_date = datetime.strptime(date_field.strip(), "%Y/%m/%d")
                    except (ValueError, IndexError):
                        assoc_date = datetime(2020, 1, 1)

                    if gene_symbol not in self.gene_disease_map:
                        self.gene_disease_map[gene_symbol] = []

                    for pheno_entry in phenotypes_field.split(";"):
                        pheno_entry = pheno_entry.strip()
                        if not pheno_entry:
                            continue

                        mim_number = self._extract_mim_number(pheno_entry)
                        self.gene_disease_map[gene_symbol].append({
                            "phenotype_description": pheno_entry,
                            "mim_number": mim_number,
                            "date": assoc_date,
                        })

                        if mim_number:
                            omim_id = f"OMIM:{mim_number}"
                            if omim_id not in self.disease_gene_map:
                                self.disease_gene_map[omim_id] = []
                            self.disease_gene_map[omim_id].append(gene_symbol)

                        key = f"{gene_symbol}:{pheno_entry}"
                        self.gene_disease_dates[key] = assoc_date
        except FileNotFoundError:
            pass

    @staticmethod
    def _extract_mim_number(pheno_str: str) -> Optional[str]:
        """Extract MIM number from phenotype description string."""
        import re

        match = re.search(r"(\d{6})", pheno_str)
        return match.group(1) if match else None

    def get_genes_for_disease(self, omim_id: str) -> List[str]:
        """Get all genes associated with a disease."""
        return self.disease_gene_map.get(omim_id, [])

    def get_diseases_for_gene(self, gene_symbol: str) -> List[dict]:
        """Get all diseases associated with a gene."""
        return self.gene_disease_map.get(gene_symbol, [])

    def get_new_associations_since(self, date: datetime) -> List[dict]:
        """Get gene-disease associations discovered after a given date."""
        results = []
        for key, assoc_date in self.gene_disease_dates.items():
            if assoc_date > date:
                gene, phenotype = key.split(":", 1)
                results.append({
                    "gene": gene,
                    "phenotype": phenotype,
                    "discovery_date": assoc_date.isoformat(),
                })
        return results

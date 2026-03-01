"""
Reanalysis Trigger Detector.

Detects when new gene-disease associations have been discovered since
a patient's last genetic test, suggesting reanalysis of existing data.
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, List
from pathlib import Path


class ReanalysisTrigger:
    """
    Check whether new gene-disease associations justify reanalyzing
    a patient's prior genetic test data.
    """

    def __init__(self, genemap_path: Optional[str] = None):
        self.gene_disease_dates: Dict[str, datetime] = {}
        self.gene_disease_map: Dict[str, List[str]] = {}

        if genemap_path and Path(genemap_path).exists():
            self._load_genemap(genemap_path)

    def _load_genemap(self, path: str):
        """Load OMIM genemap2.txt and extract gene-disease associations with dates."""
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
                        assoc_date = datetime.strptime(date_field, "%Y/%m/%d")
                    except (ValueError, IndexError):
                        assoc_date = datetime(2020, 1, 1)

                    if gene_symbol not in self.gene_disease_map:
                        self.gene_disease_map[gene_symbol] = []

                    for pheno in phenotypes_field.split(";"):
                        pheno = pheno.strip()
                        if pheno:
                            self.gene_disease_map[gene_symbol].append(pheno)
                            key = f"{gene_symbol}:{pheno}"
                            self.gene_disease_dates[key] = assoc_date
        except Exception:
            pass

    def check_reanalysis(
        self,
        differential: list,
        prior_test_date: Optional[str] = None,
        prior_test_type: Optional[str] = None,
    ) -> dict:
        """
        Check if reanalysis is recommended for any disease in the differential.

        Args:
            differential: list of disease dicts with disease_id
            prior_test_date: ISO date string of prior genetic test
            prior_test_type: type of prior test (e.g., "WES", "panel")
        """
        if not prior_test_date:
            return {
                "reanalysis_recommended": False,
                "reason": "No prior genetic test recorded",
                "new_associations": [],
            }

        try:
            test_date = datetime.fromisoformat(prior_test_date)
        except ValueError:
            return {
                "reanalysis_recommended": False,
                "reason": "Invalid test date format",
                "new_associations": [],
            }

        new_associations = []
        for key, assoc_date in self.gene_disease_dates.items():
            if assoc_date > test_date:
                gene, phenotype = key.split(":", 1)
                new_associations.append({
                    "gene": gene,
                    "phenotype": phenotype,
                    "discovery_date": assoc_date.isoformat(),
                })

        time_since_test = datetime.now() - test_date
        reanalysis_recommended = (
            len(new_associations) > 0 or time_since_test > timedelta(days=730)
        )

        reasons = []
        if new_associations:
            reasons.append(
                f"{len(new_associations)} new gene-disease associations "
                f"discovered since {prior_test_date}"
            )
        if time_since_test > timedelta(days=730):
            reasons.append(
                f"Prior {prior_test_type or 'genetic test'} is "
                f"{time_since_test.days // 365} years old"
            )

        return {
            "reanalysis_recommended": reanalysis_recommended,
            "reason": "; ".join(reasons) if reasons else "No reanalysis triggers found",
            "new_associations": new_associations[:20],
            "days_since_test": time_since_test.days,
            "prior_test_type": prior_test_type,
        }

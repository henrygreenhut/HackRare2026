"""
Synthetic Patient Generator.

Generates synthetic rare disease patient records for VAE training by
sampling phenotypes from HPOA frequency distributions and masking subsets.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class SyntheticPatientGenerator:
    """
    Generate synthetic rare disease patient records for VAE training.

    For each disease in HPOA:
        1. Get the full phenotype profile with frequencies
        2. Sample phenotypes according to their frequencies -> "true" phenotype set
        3. Randomly mask 30-70% of phenotypes -> "observed" phenotype set
        4. Record (observed_set, masked_set, true_disease) as training example
    """

    def __init__(
        self,
        disease_phenotype_map: Dict[str, Dict[str, float]],
        min_phenotypes: int = 2,
        max_phenotypes: int = 50,
        n_patients_per_disease: int = 20,
        mask_ratio_range: Tuple[float, float] = (0.3, 0.7),
        seed: int = 42,
    ):
        self.disease_phenotype_map = disease_phenotype_map
        self.min_phenotypes = min_phenotypes
        self.max_phenotypes = max_phenotypes
        self.n_patients_per_disease = n_patients_per_disease
        self.mask_ratio_range = mask_ratio_range
        self.rng = np.random.default_rng(seed)

        all_phenotypes = set()
        for phenos in disease_phenotype_map.values():
            all_phenotypes.update(phenos.keys())
        self.all_phenotypes = sorted(all_phenotypes)
        self.phenotype_to_idx = {p: i for i, p in enumerate(self.all_phenotypes)}
        self.n_phenotypes = len(self.all_phenotypes)

    def generate(self) -> List[Dict]:
        """Generate all synthetic patients."""
        patients = []
        for disease_id, pheno_freqs in self.disease_phenotype_map.items():
            if len(pheno_freqs) < self.min_phenotypes:
                continue
            for _ in range(self.n_patients_per_disease):
                patient = self._generate_one(disease_id, pheno_freqs)
                if patient is not None:
                    patients.append(patient)
        self.rng.shuffle(patients)
        return patients

    def _generate_one(
        self, disease_id: str, pheno_freqs: Dict[str, float]
    ) -> Optional[Dict]:
        """Generate a single synthetic patient."""
        true_phenotypes = []
        for hpo_id, freq in pheno_freqs.items():
            if self.rng.random() < freq:
                true_phenotypes.append(hpo_id)

        if len(true_phenotypes) < self.min_phenotypes:
            return None

        if len(true_phenotypes) > self.max_phenotypes:
            true_phenotypes = list(
                self.rng.choice(true_phenotypes, self.max_phenotypes, replace=False)
            )

        mask_ratio = self.rng.uniform(*self.mask_ratio_range)
        n_to_mask = max(1, int(len(true_phenotypes) * mask_ratio))
        n_to_keep = len(true_phenotypes) - n_to_mask

        if n_to_keep < 1:
            n_to_keep = 1
            n_to_mask = len(true_phenotypes) - 1

        indices = self.rng.permutation(len(true_phenotypes))
        observed = [true_phenotypes[i] for i in indices[:n_to_keep]]
        masked = [true_phenotypes[i] for i in indices[n_to_keep:]]

        true_vec = np.zeros(self.n_phenotypes, dtype=np.float32)
        obs_vec = np.zeros(self.n_phenotypes, dtype=np.float32)
        mask_vec = np.zeros(self.n_phenotypes, dtype=np.float32)

        for p in true_phenotypes:
            if p in self.phenotype_to_idx:
                true_vec[self.phenotype_to_idx[p]] = 1.0
        for p in observed:
            if p in self.phenotype_to_idx:
                obs_vec[self.phenotype_to_idx[p]] = 1.0
                mask_vec[self.phenotype_to_idx[p]] = 1.0

        return {
            "disease_id": disease_id,
            "true_phenotypes": true_phenotypes,
            "observed_phenotypes": observed,
            "masked_phenotypes": masked,
            "true_vector": true_vec,
            "observed_vector": obs_vec,
            "mask_vector": mask_vec,
        }

    def generate_degraded_copies(
        self, patients: list, drop_fractions: list = None
    ) -> list:
        """
        Generate copies of patients with progressively stripped phenotypes.
        Used for the progressive degradation stress test in evaluation.
        """
        if drop_fractions is None:
            drop_fractions = [0.25, 0.5, 0.75]

        degraded = []
        for patient in patients:
            for frac in drop_fractions:
                observed = patient["observed_phenotypes"]
                n_keep = max(1, int(len(observed) * (1 - frac)))
                kept = list(self.rng.choice(observed, n_keep, replace=False))
                dropped = [p for p in observed if p not in kept]
                degraded.append({
                    **patient,
                    "observed_phenotypes": kept,
                    "dropped_phenotypes": dropped,
                    "drop_fraction": frac,
                    "original_n_observed": len(observed),
                })
        return degraded

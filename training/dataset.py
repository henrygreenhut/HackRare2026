"""
PyTorch Dataset and DataLoader for synthetic patients.
"""

import torch
from torch.utils.data import Dataset
from typing import Dict, List


class PatientDataset(Dataset):
    """
    PyTorch dataset for synthetic patients.

    Each item returns:
        phenotype_embeddings: (n_observed, gnn_dim)
        phenotype_values: (n_observed, 1) all ones
        true_vector: (n_phenotypes,) full binary phenotype vector
        disease_index: int, index of true disease
        n_observed: int
    """

    def __init__(
        self,
        patients: List[Dict],
        phenotype_embeddings: torch.Tensor,
        phenotype_to_idx: Dict[str, int],
        disease_to_idx: Dict[str, int],
    ):
        self.patients = patients
        self.phenotype_embeddings = phenotype_embeddings
        self.phenotype_to_idx = phenotype_to_idx
        self.disease_to_idx = disease_to_idx
        self._n_phenotypes = len(phenotype_to_idx)

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        patient = self.patients[idx]
        obs_indices = [
            self.phenotype_to_idx[p]
            for p in patient["observed_phenotypes"]
            if p in self.phenotype_to_idx
        ]

        if not obs_indices:
            obs_indices = [0]

        true_vec = torch.zeros(self._n_phenotypes)
        for p in patient["true_phenotypes"]:
            idx = self.phenotype_to_idx.get(p)
            if idx is not None:
                true_vec[idx] = 1.0

        return {
            "phenotype_embeddings": self.phenotype_embeddings[obs_indices],
            "phenotype_values": torch.ones(len(obs_indices), 1),
            "true_vector": true_vec,
            "disease_index": self.disease_to_idx.get(patient["disease_id"], 0),
            "n_observed": len(obs_indices),
        }


def patient_collate_fn(batch: list) -> dict:
    """
    Custom collate that pads variable-length phenotype sets.

    Pads to the max observed phenotype count in the batch.
    Creates attention mask (1=real, 0=padding).
    """
    max_n = max(item["n_observed"] for item in batch)
    gnn_dim = batch[0]["phenotype_embeddings"].shape[1]
    batch_size = len(batch)

    padded_embeddings = torch.zeros(batch_size, max_n, gnn_dim)
    padded_values = torch.zeros(batch_size, max_n, 1)
    masks = torch.zeros(batch_size, max_n)
    true_vectors = torch.stack([item["true_vector"] for item in batch])
    disease_indices = torch.tensor([item["disease_index"] for item in batch])

    for i, item in enumerate(batch):
        n = item["n_observed"]
        padded_embeddings[i, :n] = item["phenotype_embeddings"]
        padded_values[i, :n] = item["phenotype_values"]
        masks[i, :n] = 1.0

    return {
        "phenotype_embeddings": padded_embeddings,
        "phenotype_values": padded_values,
        "mask": masks,
        "true_vector": true_vectors,
        "disease_index": disease_indices,
    }

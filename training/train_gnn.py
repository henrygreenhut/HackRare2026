"""
GNN Fine-tuning Script.

Fine-tunes the SHEPHERD-based GNN on a disease prediction task using
contrastive (triplet) loss.
"""

import torch
import random
from typing import List, Dict


def fine_tune_gnn(
    model,
    kg_data,
    synthetic_patients: List[Dict],
    phenotype_to_idx: Dict[str, int],
    disease_to_idx: Dict[str, int],
    epochs: int = 50,
    lr: float = 1e-4,
    batch_size: int = 512,
    device: str = "cuda",
):
    """
    Fine-tune the GNN on a disease prediction task.

    Task: given a patient's phenotype subgraph, predict the disease node.
    Loss: triplet margin loss — patient embedding should be closer to true
          disease embedding than to random disease embeddings.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    triplet_loss = torch.nn.TripletMarginLoss(margin=1.0)

    n_diseases = len(disease_to_idx)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        x_dict = {k: v.to(device) for k, v in kg_data.x_dict.items()}
        edge_dict = {k: v.to(device) for k, v in kg_data.edge_index_dict.items()}

        random.shuffle(synthetic_patients)
        for batch_start in range(0, len(synthetic_patients), batch_size):
            embeddings = model(x_dict, edge_dict)
            batch = synthetic_patients[batch_start : batch_start + batch_size]

            anchors = []
            positives = []
            negatives = []

            for patient in batch:
                obs_indices = [
                    phenotype_to_idx[p]
                    for p in patient["observed_phenotypes"]
                    if p in phenotype_to_idx
                ]
                true_disease_idx = disease_to_idx.get(patient["disease_id"])
                if not obs_indices or true_disease_idx is None:
                    continue

                patient_emb = model.encode_patient(
                    embeddings["phenotype"], obs_indices
                )
                neg_disease_idx = random.randrange(n_diseases)
                while neg_disease_idx == true_disease_idx:
                    neg_disease_idx = random.randrange(n_diseases)

                anchors.append(patient_emb)
                positives.append(embeddings["disease"][true_disease_idx])
                negatives.append(embeddings["disease"][neg_disease_idx])

            if anchors:
                anchors_t = torch.stack(anchors)
                positives_t = torch.stack(positives)
                negatives_t = torch.stack(negatives)

                loss = triplet_loss(anchors_t, positives_t, negatives_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"Epoch {epoch}: loss = {avg_loss:.4f}")

    return model

"""
GNN Fine-tuning Script.

Fine-tunes the SHEPHERD-based GNN on a disease prediction task using
contrastive (triplet) loss on a homogeneous graph.

Computes node embeddings once per epoch (single GNN forward pass) and
accumulates triplet loss across batches before a single backward + step.
"""

import logging
import torch
import random
from typing import List, Dict, Optional, Callable

log = logging.getLogger(__name__)


def fine_tune_gnn(
    model,
    edge_index,
    node_type_ranges,
    synthetic_patients: List[Dict],
    phenotype_to_idx: Dict[str, int],
    disease_to_idx: Dict[str, int],
    epochs: int = 50,
    lr: float = 1e-4,
    batch_size: int = 512,
    device: str = "cuda",
    log_fn: Optional[Callable] = None,
):
    """
    Fine-tune the GNN on a disease prediction task.

    Task: given a patient's phenotype subgraph, predict the disease node.
    Loss: triplet margin loss -- patient embedding should be closer to true
          disease embedding than to random disease embeddings.

    Embeddings are computed once per epoch; triplet losses are accumulated
    across batches and a single backward pass updates the GNN weights.
    """
    device = torch.device(device)
    model = model.to(device)
    edge_index = edge_index.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    triplet_loss_fn = torch.nn.TripletMarginLoss(margin=1.0, reduction="sum")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_diseases = len(disease_to_idx)
    pheno_start, pheno_end = node_type_ranges["phenotype"]
    disease_start, disease_end = node_type_ranges["disease"]

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Single forward pass per epoch with mixed precision
        with torch.amp.autocast("cuda", enabled=use_amp):
            all_embeddings = model(edge_index)
        pheno_embs = all_embeddings[pheno_start:pheno_end]
        disease_embs = all_embeddings[disease_start:disease_end]

        random.shuffle(synthetic_patients)

        all_anchors = []
        all_positives = []
        all_negatives = []

        for patient in synthetic_patients:
            obs_indices = [
                phenotype_to_idx[p]
                for p in patient["observed_phenotypes"]
                if p in phenotype_to_idx
            ]
            true_disease_idx = disease_to_idx.get(patient["disease_id"])
            if not obs_indices or true_disease_idx is None:
                continue

            patient_emb = model.encode_patient(pheno_embs, obs_indices)
            neg_disease_idx = random.randrange(n_diseases)
            while neg_disease_idx == true_disease_idx:
                neg_disease_idx = random.randrange(n_diseases)

            all_anchors.append(patient_emb)
            all_positives.append(disease_embs[true_disease_idx])
            all_negatives.append(disease_embs[neg_disease_idx])

        if not all_anchors:
            log.warning("Epoch %d: no valid triplets", epoch)
            continue

        # Process in chunks to control memory, accumulating into a single loss
        epoch_loss = torch.tensor(0.0, device=device, requires_grad=True)
        n_triplets = 0

        for i in range(0, len(all_anchors), batch_size):
            a = torch.stack(all_anchors[i : i + batch_size])
            p = torch.stack(all_positives[i : i + batch_size])
            n = torch.stack(all_negatives[i : i + batch_size])
            epoch_loss = epoch_loss + triplet_loss_fn(a, p, n)
            n_triplets += a.shape[0]

        avg_loss = epoch_loss / max(n_triplets, 1)
        scaler.scale(avg_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_val = avg_loss.item()
        log.info("Epoch %d: loss=%.4f  triplets=%d", epoch, loss_val, n_triplets)
        print(f"Epoch {epoch}: loss = {loss_val:.4f}  ({n_triplets} triplets)")

        if log_fn:
            log_fn({"gnn/loss": loss_val, "gnn/n_triplets": n_triplets, "gnn/epoch": epoch})

    return model

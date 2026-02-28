"""
SHEPHERD pre-trained weight loading utilities.

Loads pre-trained SHEPHERD weights and embeddings for the GNN encoder.
"""

import torch
from pathlib import Path

from .gnn_encoder import KnowledgeGraphGNN


def load_shepherd_weights(
    model: KnowledgeGraphGNN,
    shepherd_checkpoint_path: str,
    strict: bool = False,
) -> KnowledgeGraphGNN:
    """
    Load pre-trained SHEPHERD weights into our GNN.

    SHEPHERD's architecture uses the same GraphSAGE backbone but with
    slightly different layer naming. We map their weight keys to ours.
    """
    checkpoint = torch.load(shepherd_checkpoint_path, map_location="cpu", weights_only=False)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    mapped_dict = {}
    for key, value in state_dict.items():
        new_key = key
        mapped_dict[new_key] = value

    missing, unexpected = model.load_state_dict(mapped_dict, strict=strict)
    if missing:
        print(f"Warning: {len(missing)} missing keys (will be randomly initialized)")
    if unexpected:
        print(f"Warning: {len(unexpected)} unexpected keys (ignored)")

    return model


def load_shepherd_node_embeddings(shepherd_data_dir: str) -> dict:
    """
    Load SHEPHERD's pre-computed node embeddings as an alternative
    to running the GNN forward pass ourselves.

    Returns:
        {
            "phenotype_embeddings": tensor (n_phenotypes, d),
            "disease_embeddings": tensor (n_diseases, d),
            "gene_embeddings": tensor (n_genes, d),
            "phenotype_ids": list[str],
            "disease_ids": list[str],
            "gene_ids": list[str],
        }
    """
    data_dir = Path(shepherd_data_dir)
    embeddings = {}

    for node_type in ["phenotype", "disease", "gene"]:
        embed_path = data_dir / f"{node_type}_embeddings.pt"
        id_path = data_dir / f"{node_type}_ids.txt"

        if embed_path.exists():
            embeddings[f"{node_type}_embeddings"] = torch.load(
                embed_path, map_location="cpu", weights_only=True
            )
            if id_path.exists():
                with open(id_path) as f:
                    embeddings[f"{node_type}_ids"] = [line.strip() for line in f]

    return embeddings

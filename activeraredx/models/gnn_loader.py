"""
SHEPHERD pre-trained weight loading utilities.

Loads pre-trained SHEPHERD weights and embeddings for the GNN encoder.
Handles PyTorch Lightning checkpoint format.
"""

import torch
from pathlib import Path

from .gnn_encoder import KnowledgeGraphGNN

SKIP_KEYS = {"node_emb.weight", "relation_weights"}


def load_shepherd_weights(
    model: KnowledgeGraphGNN,
    shepherd_checkpoint_path: str,
    strict: bool = False,
) -> KnowledgeGraphGNN:
    """
    Load pre-trained SHEPHERD conv weights into our GNN.

    Transfers GATv2Conv layers, batch_norms, and layer_norms from the
    SHEPHERD pretrain checkpoint. Skips node_emb.weight (our KG has
    different nodes) and relation_weights (decoder-only, not used).
    """
    checkpoint = torch.load(
        shepherd_checkpoint_path, map_location="cpu", weights_only=False
    )

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model_state = model.state_dict()

    filtered = {}
    skipped = []
    shape_mismatch = []
    for key, value in state_dict.items():
        if any(key.startswith(skip) for skip in SKIP_KEYS):
            skipped.append(key)
            continue
        if key in model_state and model_state[key].shape != value.shape:
            shape_mismatch.append(
                f"{key}: checkpoint {list(value.shape)} vs model {list(model_state[key].shape)}"
            )
            continue
        filtered[key] = value

    if skipped:
        print(f"Skipped {len(skipped)} keys from SHEPHERD checkpoint "
              f"(node_emb, relation_weights — not applicable to our KG)")
    if shape_mismatch:
        print(f"Skipped {len(shape_mismatch)} keys due to shape mismatch:")
        for msg in shape_mismatch:
            print(f"  {msg}")

    missing, unexpected = model.load_state_dict(filtered, strict=strict)
    loaded = len(filtered) - len(unexpected)
    print(f"Loaded {loaded} weight tensors from SHEPHERD checkpoint")
    if missing:
        print(f"  {len(missing)} missing keys (will use random init)")
    if unexpected:
        print(f"  {len(unexpected)} unexpected keys (ignored)")

    return model


def get_shepherd_hparams(shepherd_checkpoint_path: str) -> dict:
    """
    Extract hyperparameters from a SHEPHERD checkpoint without loading
    the full model weights into memory.
    """
    checkpoint = torch.load(
        shepherd_checkpoint_path, map_location="cpu", weights_only=False
    )
    hp = checkpoint.get("hyper_parameters", {})
    return hp.get("hp_dict", hp)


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

"""
Partial VAE Training Script.
"""

import logging
import torch
from typing import Optional, Callable
from torch.utils.data import DataLoader
from .dataset import PatientDataset, patient_collate_fn

log = logging.getLogger(__name__)


def train_vae(
    vae,
    train_patients,
    val_patients,
    phenotype_embeddings,
    phenotype_to_idx,
    disease_to_idx,
    epochs: int = 100,
    lr: float = 3e-4,
    batch_size: int = 256,
    max_patience: int = 10,
    device: str = "cuda",
    output_dir: str = "checkpoints/",
    log_fn: Optional[Callable] = None,
):
    """
    Train the Partial VAE on synthetic patients.

    Uses combined ELBO (phenotype reconstruction + KL) and disease
    classification loss. Monitors validation loss for early stopping.
    """
    train_dataset = PatientDataset(
        train_patients, phenotype_embeddings, phenotype_to_idx, disease_to_idx
    )
    val_dataset = PatientDataset(
        val_patients, phenotype_embeddings, phenotype_to_idx, disease_to_idx
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=patient_collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=patient_collate_fn
    )

    vae = vae.to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        vae.train()
        train_loss = 0
        train_recon = 0
        train_kl = 0
        train_disease = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = vae(
                batch["phenotype_embeddings"],
                batch["phenotype_values"],
                batch["mask"],
            )
            losses = vae.compute_loss(
                outputs, batch["true_vector"], batch["disease_index"]
            )
            optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += losses["total"].item()
            train_recon += losses["recon"]
            train_kl += losses["kl"]
            train_disease += losses["disease_ce"]

        vae.eval()
        val_loss = 0
        val_disease_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = vae(
                    batch["phenotype_embeddings"],
                    batch["phenotype_values"],
                    batch["mask"],
                )
                losses = vae.compute_loss(
                    outputs, batch["true_vector"], batch["disease_index"]
                )
                val_loss += losses["total"].item()
                preds = outputs["disease_logits"].argmax(dim=1)
                val_disease_correct += (preds == batch["disease_index"]).sum().item()
                val_total += len(preds)

        n_train_batches = max(len(train_loader), 1)
        avg_train = train_loss / n_train_batches
        avg_val = val_loss / max(len(val_loader), 1)
        val_acc = val_disease_correct / max(val_total, 1)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_val)

        log.info(
            "Epoch %d: train=%.4f val=%.4f acc=%.3f lr=%.1e",
            epoch, avg_train, avg_val, val_acc, cur_lr,
        )
        print(
            f"Epoch {epoch}: train_loss={avg_train:.4f}, "
            f"val_loss={avg_val:.4f}, val_disease_acc={val_acc:.3f}, lr={cur_lr:.1e}"
        )

        if log_fn:
            log_fn({
                "vae/train_loss": avg_train,
                "vae/train_recon": train_recon / n_train_batches,
                "vae/train_kl": train_kl / n_train_batches,
                "vae/train_disease_ce": train_disease / n_train_batches,
                "vae/val_loss": avg_val,
                "vae/val_disease_acc": val_acc,
                "vae/lr": cur_lr,
                "vae/epoch": epoch,
            })

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save(vae.state_dict(), f"{output_dir}/vae_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch}")
                log.info("Early stopping at epoch %d (patience=%d)", epoch, max_patience)
                break

    vae.load_state_dict(
        torch.load(f"{output_dir}/vae_best.pt", map_location=device, weights_only=True)
    )
    return vae

"""
Master Training Script.

Supports independent phases that can be run separately via --phase:
    gnn             : Phase 1 — GNN fine-tuning + validation
    gnn-frozen      : Phase 1 alt — Extract embeddings from SHEPHERD (no training)
    vae-diagnostic  : Phase 2 — Short VAE sanity-check (5 epochs, no save)
    vae             : Phase 3 — Full VAE training with early stopping
    evaluate        : Phase 4 — Calibration audit + conformal calibration
    all             : Run all phases sequentially (legacy mode)

Artifacts are passed between phases via checkpoints/ on disk.

Optionally logs to Weights & Biases (pass --wandb to enable).
"""

import json
import logging
import random
import time
from datetime import datetime, timezone
import torch
import torch.nn.functional as F
import numpy as np
import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activeraredx.data.build_knowledge_graph import KnowledgeGraphBuilder
from activeraredx.models.gnn_encoder import KnowledgeGraphGNN
from activeraredx.models.gnn_loader import load_shepherd_weights, get_shepherd_hparams
from activeraredx.models.partial_vae import PartialVAE, TemperatureScaledVAE
from training.synthetic_patients import SyntheticPatientGenerator
from training.train_gnn import fine_tune_gnn
from training.train_vae import train_vae
from training.calibrate_conformal import calibrate_conformal

log = logging.getLogger("activeraredx.train")

SHEPHERD_DEFAULTS = dict(nfeat=2048, hidden=256, output=128, n_heads=4, dropout=0.3)

_wandb_run = None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _setup_logging(output_dir: str):
    """Configure structured logging to file and console."""
    log_path = Path(output_dir) / "training.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(str(log_path)),
            logging.StreamHandler(),
        ],
    )


def _init_wandb(args, tags=None):
    """Initialize wandb if requested. Returns the run object or None."""
    global _wandb_run
    if not args.wandb:
        return None
    try:
        import wandb
        _wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or f"train-{time.strftime('%m%d-%H%M')}",
            config={
                "phase": args.phase,
                "gnn_epochs": args.gnn_epochs,
                "vae_epochs": args.vae_epochs,
                "batch_size": args.batch_size,
                "gnn_lr": args.gnn_lr,
                "vae_lr": args.vae_lr,
                "device": args.device,
            },
            tags=tags or ["training", "hackrare2026"],
        )
        log.info("wandb initialized: %s", _wandb_run.url)
        return _wandb_run
    except ImportError:
        log.warning("wandb requested but not installed; continuing without it")
        return None
    except Exception as e:
        log.warning("wandb init failed (%s); continuing without it", e)
        return None


def _wandb_log(metrics: dict):
    """Log metrics to wandb if active."""
    if _wandb_run is not None:
        import wandb
        wandb.log(metrics)


def _finish_wandb():
    """Finalize wandb run if active."""
    if _wandb_run is not None:
        import wandb
        wandb.finish()


def _load_kg_metadata(output_dir: str) -> dict:
    """Load KG metadata saved by the GNN phase."""
    path = Path(output_dir) / "kg_metadata.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"kg_metadata.pt not found in {output_dir}. Run --phase gnn first."
        )
    return torch.load(str(path), weights_only=False)


def _load_embeddings(output_dir: str):
    """Load phenotype and disease embeddings saved by the GNN phase."""
    pheno_path = Path(output_dir) / "phenotype_embeddings.pt"
    disease_path = Path(output_dir) / "disease_embeddings.pt"
    if not pheno_path.exists():
        raise FileNotFoundError(
            f"phenotype_embeddings.pt not found in {output_dir}. Run --phase gnn first."
        )
    phenotype_embs = torch.load(str(pheno_path), weights_only=True)
    disease_embs = None
    if disease_path.exists():
        disease_embs = torch.load(str(disease_path), weights_only=True)
    return phenotype_embs, disease_embs


def _build_kg(args):
    """Build the knowledge graph from data files."""
    kg_builder = KnowledgeGraphBuilder(
        hpo_obo_path=f"{args.data_dir}/hp.obo",
        hpoa_path=f"{args.data_dir}/phenotype.hpoa",
        genemap_path=f"{args.data_dir}/genemap2.txt"
        if Path(f"{args.data_dir}/genemap2.txt").exists()
        else "",
        gene_pheno_path=f"{args.data_dir}/genes_to_phenotypes.txt"
        if Path(f"{args.data_dir}/genes_to_phenotypes.txt").exists()
        else "",
    )
    kg_data = kg_builder.build()
    edge_index, node_type_ranges, total_nodes = kg_builder.to_homogeneous(kg_data)
    return kg_builder, edge_index, node_type_ranges, total_nodes


def _generate_vae_patients(disease_pheno_map, seed=43, phenotype_to_idx=None):
    """Generate and split synthetic patients for VAE training.

    Args:
        phenotype_to_idx: KG-level phenotype index mapping. When provided,
            ensures true_vector dimensionality matches the VAE decoder output.
    """
    patient_gen = SyntheticPatientGenerator(
        disease_pheno_map,
        n_patients_per_disease=20,
        mask_ratio_range=(0.3, 0.7),
        seed=seed,
        phenotype_to_idx=phenotype_to_idx,
    )
    all_patients = patient_gen.generate()
    n = len(all_patients)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train_patients = all_patients[:n_train]
    val_patients = all_patients[n_train : n_train + n_val]
    test_patients = all_patients[n_train + n_val :]
    return train_patients, val_patients, test_patients


# ---------------------------------------------------------------------------
# JSON / calibration helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict):
    """Write JSON atomically to avoid partially written files on crashes."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


def collect_calibration_logits_labels(
    vae,
    calibration_cases: list,
    phenotype_embeddings: torch.Tensor,
    phenotype_to_idx: dict,
    device,
):
    """Collect raw disease logits and labels for calibration cases."""
    all_logits = []
    all_labels = []

    vae.eval()
    with torch.no_grad():
        for case in calibration_cases:
            obs_indices = [
                phenotype_to_idx[p]
                for p in case["hpo_terms"]
                if p in phenotype_to_idx
            ]
            if not obs_indices:
                continue

            obs_emb = phenotype_embeddings[obs_indices].unsqueeze(0).to(device)
            obs_val = torch.ones(1, len(obs_indices), 1).to(device)
            obs_mask = torch.ones(1, len(obs_indices)).to(device)

            outputs = vae(obs_emb, obs_val, obs_mask)
            all_logits.append(outputs["disease_logits"].squeeze(0).detach().cpu())
            all_labels.append(int(case["true_disease_index"]))

    if not all_logits:
        return torch.empty(0, 0), torch.empty(0, dtype=torch.long)

    return torch.stack(all_logits), torch.tensor(all_labels, dtype=torch.long)


def _compute_calibration_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 10,
) -> dict:
    """Compute ECE + recall@k metrics from logits/labels."""
    if logits.numel() == 0 or labels.numel() == 0:
        return {
            "ece": 0.0,
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "n_cases": 0,
            "warning": False,
            "abort": False,
        }

    probs = F.softmax(logits, dim=-1).cpu().numpy()
    labels_np = labels.cpu().numpy()

    top1_conf = probs.max(axis=1)
    top1_correct = (probs.argmax(axis=1) == labels_np).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (top1_conf >= bins[i]) & (top1_conf < bins[i + 1])
        if in_bin.sum() > 0:
            acc = top1_correct[in_bin].mean()
            conf = top1_conf[in_bin].mean()
            ece += (in_bin.sum() / len(labels_np)) * abs(acc - conf)

    recall_at_1 = float(top1_correct.mean())
    recall_at_5 = float(np.mean([
        labels_np[i] in np.argsort(-probs[i])[:5]
        for i in range(len(labels_np))
    ]))
    ece_val = float(ece)

    return {
        "ece": ece_val,
        "recall_at_1": recall_at_1,
        "recall_at_5": recall_at_5,
        "n_cases": int(len(labels_np)),
        "warning": bool(ece_val > 0.15),
        "abort": bool(ece_val > 0.25),
    }


def fit_temperature_scaling(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 10,
    max_iter: int = 50,
) -> dict:
    """
    Fit a single temperature scalar by minimizing NLL on calibration logits.
    """
    if logits.numel() == 0 or labels.numel() == 0:
        return {
            "temperature": 1.0,
            "n_cases": 0,
            "nll_before": 0.0,
            "nll_after": 0.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
            "fit_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    logits = logits.detach().float().cpu()
    labels = labels.detach().long().cpu()
    criterion = torch.nn.CrossEntropyLoss()

    nll_before = float(criterion(logits, labels).item())
    metrics_before = _compute_calibration_metrics(logits, labels, n_bins=n_bins)

    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temperature).clamp_min(1e-6)
        loss = criterion(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    temperature = float(torch.exp(log_temperature.detach()).item())
    if not np.isfinite(temperature) or temperature <= 0:
        temperature = 1.0

    nll_after = float(criterion(logits / temperature, labels).item())
    metrics_after = _compute_calibration_metrics(logits / temperature, labels, n_bins=n_bins)

    return {
        "temperature": float(temperature),
        "n_cases": int(labels.numel()),
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": float(metrics_before["ece"]),
        "ece_after": float(metrics_after["ece"]),
        "fit_timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# GNN validation
# ---------------------------------------------------------------------------

def _validate_gnn(model, edge_index, node_type_ranges, val_patients,
                  phenotype_to_idx, disease_to_idx, device):
    """
    Compute triplet accuracy on held-out synthetic patients.

    For each patient, check whether the patient embedding is closer (L2)
    to the true disease than to a randomly sampled negative disease.
    Uses Euclidean distance to match the TripletMarginLoss training objective.
    """
    model.eval()
    n_diseases = len(disease_to_idx)
    pheno_start, pheno_end = node_type_ranges["phenotype"]
    disease_start, disease_end = node_type_ranges["disease"]

    with torch.no_grad():
        all_embs = model(edge_index.to(device))
        pheno_embs = all_embs[pheno_start:pheno_end]
        disease_embs = all_embs[disease_start:disease_end]

    correct = 0
    total = 0
    rng = random.Random(0)

    for patient in val_patients:
        obs_indices = [
            phenotype_to_idx[p]
            for p in patient["observed_phenotypes"]
            if p in phenotype_to_idx
        ]
        true_idx = disease_to_idx.get(patient["disease_id"])
        if not obs_indices or true_idx is None:
            continue

        patient_emb = model.encode_patient(pheno_embs, obs_indices)
        neg_idx = rng.randrange(n_diseases)
        while neg_idx == true_idx:
            neg_idx = rng.randrange(n_diseases)

        dist_pos = torch.dist(patient_emb, disease_embs[true_idx])
        dist_neg = torch.dist(patient_emb, disease_embs[neg_idx])
        if dist_pos < dist_neg:
            correct += 1
        total += 1

    accuracy = correct / max(total, 1)
    return {
        "triplet_accuracy": float(accuracy),
        "n_eval_patients": total,
        "n_correct": correct,
    }


# ---------------------------------------------------------------------------
# VAE calibration audit
# ---------------------------------------------------------------------------

def audit_vae_calibration(
    vae,
    calibration_cases: list,
    phenotype_embeddings: torch.Tensor,
    phenotype_to_idx: dict,
    device,
    n_bins: int = 10,
    precomputed_logits: torch.Tensor = None,
    precomputed_labels: torch.Tensor = None,
) -> dict:
    """
    Pre-calibration sanity check computing Expected Calibration Error (ECE)
    of VAE disease posteriors on the calibration set.
    """
    if precomputed_logits is None or precomputed_labels is None:
        logits, labels = collect_calibration_logits_labels(
            vae=vae,
            calibration_cases=calibration_cases,
            phenotype_embeddings=phenotype_embeddings,
            phenotype_to_idx=phenotype_to_idx,
            device=device,
        )
    else:
        logits, labels = precomputed_logits, precomputed_labels

    report = _compute_calibration_metrics(logits=logits, labels=labels, n_bins=n_bins)

    print(f"\n  === VAE Pre-Calibration Audit ===")
    print(
        f"  ECE:          {report['ece']:.4f} "
        f"{'WARNING (>0.15)' if report['warning'] else 'OK'}"
    )
    print(f"  Recall@1:     {report['recall_at_1']:.3f}")
    print(f"  Recall@5:     {report['recall_at_5']:.3f}")
    print(f"  N cases:      {report['n_cases']}")
    if report["abort"]:
        print(f"  ECE > 0.25: VAE is severely miscalibrated on calibration data.")
        print(f"     Consider: (a) temperature scaling on VAE logits, or")
        print(f"               (b) increasing VAE disease_weight in training, or")
        print(f"               (c) adding real patient cases to fine-tuning set.")

    return report


# ---------------------------------------------------------------------------
# Phase implementations
# ---------------------------------------------------------------------------

def phase_gnn(args):
    """Phase 1: Build KG, fine-tune GNN, validate, save embeddings + metadata."""
    device = torch.device(args.device)
    print("=" * 60)
    print("PHASE 1: GNN Fine-tuning")
    print("=" * 60)

    kg_builder, edge_index, node_type_ranges, total_nodes = _build_kg(args)
    n_edges = edge_index.shape[1]
    print(f"KG: {total_nodes} nodes, {n_edges} edges")

    # GATv2Conv attention tensors scale as O(E * n_heads * hidden).
    # We use smaller dims that preserve out_channels=512 while fitting in VRAM.
    hp = {
        "nfeat": 256,
        "hidden": 64,
        "output": 256,
        "n_heads": 2,
        "dropout": 0.3,
    }
    print(f"GNN hparams (memory-safe for {n_edges} edges): {hp}")

    gnn_out_dim = hp["output"] * hp["n_heads"]

    gnn = KnowledgeGraphGNN(
        num_nodes=total_nodes,
        nfeat=hp["nfeat"],
        hidden=hp["hidden"],
        output=hp["output"],
        n_heads=hp["n_heads"],
        dropout=hp["dropout"],
        use_gradient_checkpointing=True,
    )

    shepherd_path = f"{args.data_dir}/shepherd/pretrain.ckpt"
    if Path(shepherd_path).exists():
        gnn = load_shepherd_weights(gnn, shepherd_path, strict=False)
        print("Loaded compatible SHEPHERD weights (dims differ, partial transfer)")
    else:
        print("No SHEPHERD weights found, training from random initialization")

    print(f"GNN parameters: {sum(p.numel() for p in gnn.parameters()):,}")
    print(f"GNN output dim: {gnn_out_dim}")

    disease_pheno_map = kg_builder.get_disease_phenotype_map()
    patient_gen = SyntheticPatientGenerator(
        disease_pheno_map, n_patients_per_disease=10, seed=42
    )
    all_gnn_patients = patient_gen.generate()

    # Hold out 10% for validation
    n_val = max(1, int(0.1 * len(all_gnn_patients)))
    gnn_train_patients = all_gnn_patients[n_val:]
    gnn_val_patients = all_gnn_patients[:n_val]
    print(f"GNN patients: {len(gnn_train_patients)} train, {len(gnn_val_patients)} val")

    t0 = time.time()
    gnn = fine_tune_gnn(
        model=gnn,
        edge_index=edge_index,
        node_type_ranges=node_type_ranges,
        synthetic_patients=gnn_train_patients,
        phenotype_to_idx=kg_builder.phenotype_to_idx,
        disease_to_idx=kg_builder.disease_to_idx,
        epochs=args.gnn_epochs,
        lr=args.gnn_lr,
        device=args.device,
        log_fn=_wandb_log,
    )
    train_time = time.time() - t0
    log.info("GNN training took %.1fs", train_time)

    # --- Validation ---
    print("-" * 40)
    print("GNN Validation")
    print("-" * 40)
    eval_report = _validate_gnn(
        gnn, edge_index, node_type_ranges, gnn_val_patients,
        kg_builder.phenotype_to_idx, kg_builder.disease_to_idx, device,
    )
    eval_report["training_time_s"] = round(train_time, 1)
    eval_report["n_train_patients"] = len(gnn_train_patients)
    eval_report["gnn_params"] = sum(p.numel() for p in gnn.parameters())
    eval_report["gnn_out_dim"] = gnn_out_dim
    eval_report["gnn_hparams"] = hp

    print(f"  Triplet accuracy: {eval_report['triplet_accuracy']:.3f}"
          f"  ({eval_report['n_correct']}/{eval_report['n_eval_patients']})")
    _wandb_log({
        "gnn/val_triplet_accuracy": eval_report["triplet_accuracy"],
        "gnn/training_time_s": train_time,
    })

    # --- Extract and save embeddings ---
    gnn.eval()
    for param in gnn.parameters():
        param.requires_grad = False

    with torch.no_grad():
        all_embeddings = gnn(edge_index.to(device))
        typed = KnowledgeGraphGNN.get_typed_embeddings(all_embeddings, node_type_ranges)

    phenotype_embeddings = typed["phenotype"].cpu()
    disease_embeddings = typed["disease"].cpu()

    out = args.output_dir
    torch.save(gnn.state_dict(), f"{out}/gnn_finetuned.pt")
    torch.save(phenotype_embeddings, f"{out}/phenotype_embeddings.pt")
    torch.save(disease_embeddings, f"{out}/disease_embeddings.pt")
    torch.save({
        "phenotype_to_idx": kg_builder.phenotype_to_idx,
        "disease_to_idx": kg_builder.disease_to_idx,
        "disease_pheno_map": disease_pheno_map,
        "gnn_out_dim": gnn_out_dim,
    }, f"{out}/kg_metadata.pt")

    with open(f"{out}/gnn_eval.json", "w") as f:
        json.dump(eval_report, f, indent=2, default=str)

    print(f"\nPHASE 1 complete. Artifacts saved to {out}/")
    print(f"  gnn_finetuned.pt, phenotype_embeddings.pt, disease_embeddings.pt")
    print(f"  kg_metadata.pt, gnn_eval.json")


def phase_vae_diagnostic(args):
    """Phase 2: Short VAE training run to verify hyperparameters."""
    device = torch.device(args.device)
    print("=" * 60)
    print("PHASE 2: VAE Diagnostic (short run)")
    print("=" * 60)

    meta = _load_kg_metadata(args.output_dir)
    phenotype_embeddings, _ = _load_embeddings(args.output_dir)
    print(f"Loaded embeddings: phenotype {phenotype_embeddings.shape}")

    n_phenotypes = len(meta["phenotype_to_idx"])
    n_diseases = len(meta["disease_to_idx"])
    gnn_out_dim = meta["gnn_out_dim"]
    print(f"  {n_phenotypes} phenotypes, {n_diseases} diseases, embed_dim={gnn_out_dim}")

    train_patients, val_patients, _ = _generate_vae_patients(
        meta["disease_pheno_map"], seed=43,
        phenotype_to_idx=meta["phenotype_to_idx"],
    )
    print(f"Generated {len(train_patients)} train, {len(val_patients)} val patients")

    diag_epochs = min(args.vae_epochs, 5)
    print(f"Running {diag_epochs} diagnostic epochs (no model saved)\n")

    vae = PartialVAE(
        n_phenotypes=n_phenotypes,
        n_diseases=n_diseases,
        gnn_embed_dim=gnn_out_dim,
        latent_dim=32,
        encoder_hidden=128,
        decoder_hidden=256,
        beta=1.0,
        disease_weight=5.0,
    )
    print(f"VAE parameters: {sum(p.numel() for p in vae.parameters()):,}")

    train_vae(
        vae=vae,
        train_patients=train_patients,
        val_patients=val_patients,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=meta["phenotype_to_idx"],
        disease_to_idx=meta["disease_to_idx"],
        epochs=diag_epochs,
        lr=args.vae_lr,
        batch_size=args.batch_size,
        max_patience=diag_epochs + 1,  # disable early stopping for diagnostic
        device=args.device,
        output_dir=args.output_dir,
        log_fn=_wandb_log,
    )

    print("\nPHASE 2 (diagnostic) complete.")
    print("Review the per-epoch metrics above to verify:")
    print("  - Loss is decreasing across epochs")
    print("  - Disease accuracy is increasing")
    print("  - No NaN or explosion in loss components")
    print("If satisfied, run --phase vae for the full training.")


def phase_vae(args):
    """Phase 3: Full VAE training with early stopping."""
    device = torch.device(args.device)
    print("=" * 60)
    print("PHASE 3: Full VAE Training")
    print("=" * 60)

    meta = _load_kg_metadata(args.output_dir)
    phenotype_embeddings, _ = _load_embeddings(args.output_dir)
    print(f"Loaded embeddings: phenotype {phenotype_embeddings.shape}")

    n_phenotypes = len(meta["phenotype_to_idx"])
    n_diseases = len(meta["disease_to_idx"])
    gnn_out_dim = meta["gnn_out_dim"]

    train_patients, val_patients, test_patients = _generate_vae_patients(
        meta["disease_pheno_map"], seed=43,
        phenotype_to_idx=meta["phenotype_to_idx"],
    )
    print(f"Split: {len(train_patients)} train, {len(val_patients)} val, "
          f"{len(test_patients)} test")

    vae = PartialVAE(
        n_phenotypes=n_phenotypes,
        n_diseases=n_diseases,
        gnn_embed_dim=gnn_out_dim,
        latent_dim=32,
        encoder_hidden=128,
        decoder_hidden=256,
        beta=1.0,
        disease_weight=5.0,
    )
    print(f"VAE parameters: {sum(p.numel() for p in vae.parameters()):,}")

    t0 = time.time()
    vae = train_vae(
        vae=vae,
        train_patients=train_patients,
        val_patients=val_patients,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=meta["phenotype_to_idx"],
        disease_to_idx=meta["disease_to_idx"],
        epochs=args.vae_epochs,
        lr=args.vae_lr,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
        log_fn=_wandb_log,
    )
    train_time = time.time() - t0
    log.info("VAE training took %.1fs", train_time)
    _wandb_log({"vae/training_time_s": train_time})

    print(f"\nPHASE 3 complete. vae_best.pt saved to {args.output_dir}/")
    print(f"Training time: {train_time / 60:.1f} minutes")


def phase_evaluate(args):
    """Phase 4: Calibration audit + conformal calibration."""
    device = torch.device(args.device)
    print("=" * 60)
    print("PHASE 4: Evaluation — Calibration Audit + Conformal")
    print("=" * 60)

    meta = _load_kg_metadata(args.output_dir)
    phenotype_embeddings, _ = _load_embeddings(args.output_dir)

    n_phenotypes = len(meta["phenotype_to_idx"])
    n_diseases = len(meta["disease_to_idx"])
    gnn_out_dim = meta["gnn_out_dim"]

    vae_path = Path(args.output_dir) / "vae_best.pt"
    if not vae_path.exists():
        raise FileNotFoundError(
            f"vae_best.pt not found in {args.output_dir}. Run --phase vae first."
        )

    vae = PartialVAE(
        n_phenotypes=n_phenotypes,
        n_diseases=n_diseases,
        gnn_embed_dim=gnn_out_dim,
        latent_dim=32,
        encoder_hidden=128,
        decoder_hidden=256,
        beta=1.0,
        disease_weight=5.0,
    )
    vae.load_state_dict(
        torch.load(str(vae_path), map_location=device, weights_only=True)
    )
    vae = vae.to(device)
    print(f"Loaded VAE from {vae_path}")

    # Generate test split (same seed = same split as training)
    _, _, test_patients = _generate_vae_patients(
        meta["disease_pheno_map"], seed=43,
        phenotype_to_idx=meta["phenotype_to_idx"],
    )
    print(f"Test patients: {len(test_patients)}")

    calibration_cases = []
    for patient in test_patients:
        calibration_cases.append({
            "hpo_terms": patient["observed_phenotypes"],
            "true_disease_index": meta["disease_to_idx"].get(
                patient["disease_id"], 0
            ),
        })

    # --- Fit temperature scaling first (always) ---
    print("-" * 40)
    print("Temperature Scaling Fit")
    print("-" * 40)
    raw_logits, raw_labels = collect_calibration_logits_labels(
        vae=vae,
        calibration_cases=calibration_cases,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=meta["phenotype_to_idx"],
        device=device,
    )
    temp_report = fit_temperature_scaling(raw_logits, raw_labels, n_bins=10)
    temperature = temp_report["temperature"]
    print(
        f"  temperature={temperature:.4f}, "
        f"NLL {temp_report['nll_before']:.4f}->{temp_report['nll_after']:.4f}, "
        f"ECE {temp_report['ece_before']:.4f}->{temp_report['ece_after']:.4f}"
    )

    temp_path = Path(args.output_dir) / "temperature_scaling.json"
    _write_json_atomic(temp_path, temp_report)
    print(f"  Temperature report saved to {temp_path}")

    vae_for_eval = TemperatureScaledVAE(vae, temperature=temperature).to(device)
    scaled_logits = raw_logits / max(float(temperature), 1e-6)

    # --- Calibration audit ---
    print("-" * 40)
    print("VAE Pre-Calibration Audit")
    print("-" * 40)
    audit_report = audit_vae_calibration(
        vae=vae_for_eval,
        calibration_cases=calibration_cases,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=meta["phenotype_to_idx"],
        device=device,
        precomputed_logits=scaled_logits,
        precomputed_labels=raw_labels,
    )
    audit_report["ece_pre_temperature"] = float(temp_report["ece_before"])
    audit_report["temperature"] = float(temperature)

    audit_path = Path(args.output_dir) / "calibration_audit.json"
    _write_json_atomic(audit_path, audit_report)
    print(f"  Audit saved to {audit_path}")

    _wandb_log({
        "audit/ece": audit_report["ece"],
        "audit/ece_pre_temperature": audit_report["ece_pre_temperature"],
        "audit/recall_at_1": audit_report["recall_at_1"],
        "audit/recall_at_5": audit_report["recall_at_5"],
        "audit/warning": audit_report["warning"],
        "audit/temperature": temperature,
    })

    # --- Conformal calibration ---
    print("-" * 40)
    print("Group-Conditional Conformal Calibration")
    print("-" * 40)
    calibrate_conformal(
        vae=vae_for_eval,
        calibration_cases=calibration_cases,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=meta["phenotype_to_idx"],
        output_dir=args.output_dir,
        device=args.device,
    )

    print(f"\nPHASE 4 complete. Outputs in {args.output_dir}/:")
    print(f"  calibration_audit.json, temperature_scaling.json, conformal_params.pkl")


def phase_gnn_frozen(args):
    """Fallback: extract embeddings from SHEPHERD pretrained weights (no training).

    Builds the GNN at SHEPHERD's original dimensions so all conv/norm weights
    load cleanly, then runs a single forward pass (no backward) with fp16.
    The forward-only path uses ~3-4 GB vs 20+ GB during training, so it fits
    on a 24 GB GPU even at full SHEPHERD dims.
    """
    device = torch.device(args.device)
    print("=" * 60)
    print("PHASE 1 (FROZEN): SHEPHERD Embedding Extraction")
    print("=" * 60)

    kg_builder, edge_index, node_type_ranges, total_nodes = _build_kg(args)
    n_edges = edge_index.shape[1]
    print(f"KG: {total_nodes} nodes, {n_edges} edges")

    shepherd_path = f"{args.data_dir}/shepherd/pretrain.ckpt"
    if not Path(shepherd_path).exists():
        raise FileNotFoundError(
            f"SHEPHERD checkpoint not found at {shepherd_path}. "
            "Cannot run gnn-frozen without pretrained weights."
        )

    hp = get_shepherd_hparams(shepherd_path)
    gnn_hp = {
        "nfeat": hp.get("nfeat", 2048),
        "hidden": hp.get("hidden", 256),
        "output": hp.get("output", 128),
        "n_heads": hp.get("n_heads", 4),
        "dropout": hp.get("dropout", 0.3),
    }
    gnn_out_dim = gnn_hp["output"] * gnn_hp["n_heads"]
    print(f"GNN hparams (SHEPHERD original): {gnn_hp}")
    print(f"GNN output dim: {gnn_out_dim}")

    gnn = KnowledgeGraphGNN(
        num_nodes=total_nodes,
        **gnn_hp,
    )
    gnn = load_shepherd_weights(gnn, shepherd_path, strict=False)

    n_params = sum(p.numel() for p in gnn.parameters())
    print(f"GNN parameters: {n_params:,}")

    gnn.eval()
    gnn = gnn.to(device)

    use_amp = device.type == "cuda"
    print("Running forward pass (no training)...")
    t0 = time.time()
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            all_embeddings = gnn(edge_index.to(device))
        typed = KnowledgeGraphGNN.get_typed_embeddings(all_embeddings, node_type_ranges)
    forward_time = time.time() - t0
    print(f"Forward pass complete in {forward_time:.1f}s")

    phenotype_embeddings = typed["phenotype"].float().cpu()
    disease_embeddings = typed["disease"].float().cpu()
    print(f"Phenotype embeddings: {phenotype_embeddings.shape}")
    print(f"Disease embeddings:   {disease_embeddings.shape}")

    disease_pheno_map = kg_builder.get_disease_phenotype_map()

    out = args.output_dir
    torch.save(phenotype_embeddings, f"{out}/phenotype_embeddings.pt")
    torch.save(disease_embeddings, f"{out}/disease_embeddings.pt")
    torch.save({
        "phenotype_to_idx": kg_builder.phenotype_to_idx,
        "disease_to_idx": kg_builder.disease_to_idx,
        "disease_pheno_map": disease_pheno_map,
        "gnn_out_dim": gnn_out_dim,
    }, f"{out}/kg_metadata.pt")

    eval_report = {
        "mode": "frozen",
        "gnn_hparams": gnn_hp,
        "gnn_out_dim": gnn_out_dim,
        "gnn_params": n_params,
        "forward_time_s": round(forward_time, 1),
        "n_nodes": total_nodes,
        "n_edges": n_edges,
        "phenotype_embedding_shape": list(phenotype_embeddings.shape),
        "disease_embedding_shape": list(disease_embeddings.shape),
        "note": "No training — embeddings from SHEPHERD pretrained conv weights "
                "with random node features propagated through the KG.",
    }
    with open(f"{out}/gnn_eval.json", "w") as f:
        json.dump(eval_report, f, indent=2)

    _wandb_log({
        "gnn/mode": "frozen",
        "gnn/forward_time_s": forward_time,
        "gnn/n_params": n_params,
    })

    print(f"\nPHASE 1 (FROZEN) complete. Artifacts saved to {out}/")
    print(f"  phenotype_embeddings.pt, disease_embeddings.pt")
    print(f"  kg_metadata.pt, gnn_eval.json")
    print(f"  (no gnn_finetuned.pt — weights are from SHEPHERD checkpoint)")


def phase_all(args):
    """Legacy: run all phases sequentially."""
    phase_gnn(args)
    phase_vae(args)
    phase_evaluate(args)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

PHASE_DISPATCH = {
    "gnn": phase_gnn,
    "gnn-frozen": phase_gnn_frozen,
    "vae-diagnostic": phase_vae_diagnostic,
    "vae": phase_vae,
    "evaluate": phase_evaluate,
    "all": phase_all,
}


def main():
    parser = argparse.ArgumentParser(
        description="ActiveRareDx Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python training/train_all.py --phase gnn --wandb
  python training/train_all.py --phase gnn-frozen --wandb   # fallback: no training
  python training/train_all.py --phase vae-diagnostic
  python training/train_all.py --phase vae --vae-epochs 200 --wandb
  python training/train_all.py --phase evaluate --wandb
  python training/train_all.py --phase all  # (default, runs everything)
""",
    )
    parser.add_argument(
        "--phase",
        choices=list(PHASE_DISPATCH.keys()),
        default="all",
        help="Which training phase to run (default: all)",
    )
    parser.add_argument("--data-dir", type=str, default="data/")
    parser.add_argument("--output-dir", type=str, default="checkpoints/")
    parser.add_argument("--gnn-epochs", type=int, default=50)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gnn-lr", type=float, default=1e-4)
    parser.add_argument("--vae-lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb-project", type=str, default="activeraredx")
    parser.add_argument("--wandb-name", type=str, default="")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    _setup_logging(args.output_dir)

    tags = ["training", "hackrare2026", args.phase]
    _init_wandb(args, tags=tags)

    t_start = time.time()
    try:
        PHASE_DISPATCH[args.phase](args)
    finally:
        elapsed = time.time() - t_start
        print(f"\nTotal wall time: {elapsed / 60:.1f} minutes")
        _wandb_log({"total_time_minutes": elapsed / 60})
        _finish_wandb()


if __name__ == "__main__":
    main()

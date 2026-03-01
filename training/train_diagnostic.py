"""
Stage 1 Diagnostic Training Script for ActiveRareDx Partial VAE.

Runs a short instrumented training run (default 20 epochs) to detect common
VAE failure modes before committing to a full training run. Evaluates four
health conditions and produces a structured verdict.

All hyperparameters are passed via CLI arguments — nothing is hardcoded.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activeraredx.data.build_knowledge_graph import KnowledgeGraphBuilder
from activeraredx.models.partial_vae import PartialVAE
from training.synthetic_patients import SyntheticPatientGenerator
from training.dataset import PatientDataset, patient_collate_fn


def parse_args():
    p = argparse.ArgumentParser(
        description="ActiveRareDx VAE Diagnostic Training (Stage 1)"
    )
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--latent-dim", type=int, required=True)
    p.add_argument("--encoder-hidden", type=int, required=True)
    p.add_argument("--decoder-hidden", type=int, required=True)
    p.add_argument("--disease-weight", type=float, required=True)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--kl-annealing-epochs", type=int, required=True)
    p.add_argument("--free-bits", type=float, required=True)
    p.add_argument("--min-observed-phenotypes", type=int, required=True)
    p.add_argument("--gnn-embed-dim", type=int, required=True)
    p.add_argument("--device", type=str, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--phenotype-embeddings", type=str, required=True)
    p.add_argument("--disease-embeddings", type=str, required=True)
    p.add_argument("--diagnostic-mode", action="store_true")
    return p.parse_args()


def compute_diagnostic_loss(outputs, true_vector, disease_index, epoch, args):
    """Compute VAE loss with KL annealing and free bits.

    Returns (total_loss_tensor, metrics_dict). The metrics dict contains
    scalar values for logging; the total_loss tensor is for backprop.
    """
    mu, logvar = outputs["mu"], outputs["logvar"]

    recon_loss = F.binary_cross_entropy(
        outputs["phenotype_recon"], true_vector, reduction="mean"
    )

    # Per-element KL: -0.5 * (1 + log(sigma^2) - mu^2 - sigma^2)
    kl_elements = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # (B, D)

    # Raw KL for monitoring: total per sample, averaged over batch
    kl_raw = kl_elements.sum(dim=1).mean()

    # Free bits: clamp per-dimension KL before reduction (for loss only)
    kl_clamped = torch.clamp(kl_elements, min=args.free_bits)
    # Use mean over all elements to match existing compute_loss scale
    kl_for_loss = kl_clamped.mean()

    # Linear KL annealing warmup
    if args.kl_annealing_epochs > 0:
        kl_annealing_weight = min(1.0, epoch / args.kl_annealing_epochs)
    else:
        kl_annealing_weight = 1.0

    disease_loss = F.cross_entropy(
        outputs["disease_logits"], disease_index, reduction="mean"
    )

    total = (
        recon_loss
        + kl_annealing_weight * args.beta * kl_for_loss
        + args.disease_weight * disease_loss
    )

    return total, {
        "recon_loss": recon_loss.item(),
        "kl_raw": kl_raw.item(),
        "kl_per_dim": kl_raw.item() / args.latent_dim,
        "kl_annealing_weight": kl_annealing_weight,
        "disease_loss": disease_loss.item(),
        "total_loss": total.item(),
    }


def run_epoch(vae, loader, optimizer, device, epoch, args, is_train=True):
    """Run one training or validation epoch.

    Returns (metrics_dict, nan_epoch). If NaN/Inf is detected, metrics_dict
    is None and nan_epoch is the epoch number.
    """
    vae.train() if is_train else vae.eval()

    sums = {"total_loss": 0.0, "recon_loss": 0.0, "kl_raw": 0.0, "disease_loss": 0.0}
    kl_annealing_weight = 0.0
    n_batches = 0
    top1_correct = 0
    top5_correct = 0
    total_samples = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = vae(
                batch["phenotype_embeddings"],
                batch["phenotype_values"],
                batch["mask"],
            )
            loss, bm = compute_diagnostic_loss(
                outputs, batch["true_vector"], batch["disease_index"], epoch, args,
            )

            if math.isnan(loss.item()) or math.isinf(loss.item()):
                return None, epoch

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)
                optimizer.step()

            for k in sums:
                sums[k] += bm[k]
            kl_annealing_weight = bm["kl_annealing_weight"]
            n_batches += 1

            if not is_train:
                preds = outputs["disease_logits"].argmax(dim=1)
                top1_correct += (preds == batch["disease_index"]).sum().item()
                k = min(5, outputs["disease_logits"].shape[1])
                _, topk = outputs["disease_logits"].topk(k, dim=1)
                top5_correct += (
                    topk == batch["disease_index"].unsqueeze(1)
                ).any(dim=1).sum().item()
                total_samples += len(preds)

    n = max(n_batches, 1)
    metrics = {k: v / n for k, v in sums.items()}
    metrics["kl_per_dim"] = metrics["kl_raw"] / args.latent_dim
    metrics["kl_annealing_weight"] = kl_annealing_weight

    if not is_train and total_samples > 0:
        metrics["top1_acc"] = top1_correct / total_samples
        metrics["top5_acc"] = top5_correct / total_samples
    elif not is_train:
        metrics["top1_acc"] = 0.0
        metrics["top5_acc"] = 0.0

    return metrics, None


# ---------------------------------------------------------------------------
# Verdict logic
# ---------------------------------------------------------------------------

def compute_verdict(metrics_log, args):
    """Evaluate the four diagnostic conditions on collected metrics."""
    verdict = {"conditions": {}, "overall": "PASS", "recommendation": ""}

    # Find last valid (non-NaN) epoch record
    valid = [m for m in metrics_log if not m.get("nan_detected", False)]
    final = valid[-1] if valid else {}

    # -- Condition 1: No Posterior Collapse --
    kl_per_dim = final.get("val_kl_per_dim", 0.0)
    c1_pass = kl_per_dim > 0.1
    verdict["conditions"]["posterior_collapse"] = {
        "name": "No Posterior Collapse",
        "status": "PASS" if c1_pass else "FAIL",
        "measured_value": round(kl_per_dim, 6),
        "threshold": 0.1,
        "unit": "nats per latent dim",
    }

    # -- Condition 2: No Gradient Explosion --
    nan_epoch = None
    for m in metrics_log:
        if m.get("nan_detected", False):
            nan_epoch = m["epoch"]
            break
    c2_pass = nan_epoch is None
    verdict["conditions"]["gradient_explosion"] = {
        "name": "No Gradient Explosion",
        "status": "PASS" if c2_pass else "FAIL",
        "nan_epoch": nan_epoch,
    }

    # -- Condition 3: Disease Learning Signal Present --
    top1_acc = final.get("val_top1_acc", 0.0)
    c3_pass = top1_acc > 0.01
    verdict["conditions"]["disease_signal"] = {
        "name": "Disease Learning Signal Present",
        "status": "PASS" if c3_pass else "FAIL",
        "measured_value": round(top1_acc, 6),
        "threshold": 0.01,
        "unit": "top-1 accuracy",
    }

    # -- Condition 4: Objectives Not Fighting --
    # Linear trend of val recon and val disease loss over epochs 10–20
    trend = [m for m in valid if m["epoch"] >= 10]
    c4_status = "PASS"
    recon_slope = 0.0
    disease_slope = 0.0
    if len(trend) >= 2:
        xs = np.array([m["epoch"] for m in trend], dtype=float)
        recon_slope = float(np.polyfit(xs, [m["val_recon_loss"] for m in trend], 1)[0])
        disease_slope = float(np.polyfit(xs, [m["val_disease_loss"] for m in trend], 1)[0])
        if (recon_slope > 0) != (disease_slope > 0) and recon_slope != 0 and disease_slope != 0:
            c4_status = "WARNING"
    verdict["conditions"]["objectives_fighting"] = {
        "name": "Objectives Not Fighting",
        "status": c4_status,
        "recon_slope": round(recon_slope, 8),
        "disease_slope": round(disease_slope, 8),
        "epoch_range": "10-20",
    }

    # -- Overall verdict and recommendation (priority order: C2 > C1 > C3 > C4) --
    if not c2_pass:
        verdict["overall"] = "FAIL"
        verdict["recommendation"] = (
            f"DO NOT PROCEED. Restart with --lr 1e-4 (half the current rate). "
            f"Gradient explosion detected at epoch {nan_epoch}."
        )
    elif not c1_pass:
        verdict["overall"] = "FAIL"
        verdict["recommendation"] = (
            "DO NOT PROCEED. Restart with --kl-annealing-epochs 40 and "
            "--free-bits 1.0. KL collapsed — the latent space is not being used."
        )
    elif not c3_pass:
        verdict["overall"] = "FAIL"
        verdict["recommendation"] = (
            "DO NOT PROCEED. Check that disease label indices are correctly "
            "aligned with the disease embedding matrix. If alignment is "
            "confirmed, restart with --disease-weight 3.0."
        )
    elif c4_status == "WARNING":
        verdict["overall"] = "WARNING"
        verdict["recommendation"] = (
            "PROCEED WITH CAUTION. Objectives showed opposing trends. "
            "Monitor closely in full run. Consider reducing --disease-weight "
            "to 1.5 if the pattern persists past epoch 30."
        )
    else:
        verdict["overall"] = "PASS"
        full_cmd = (
            f"sbatch training/slurm_train.sh\n"
            f"  # Or run directly with the validated hyperparameters:\n"
            f"  python training/train_diagnostic.py \\\n"
            f"    --epochs 100 \\\n"
            f"    --batch-size {args.batch_size} \\\n"
            f"    --lr {args.lr} \\\n"
            f"    --latent-dim {args.latent_dim} \\\n"
            f"    --encoder-hidden {args.encoder_hidden} \\\n"
            f"    --decoder-hidden {args.decoder_hidden} \\\n"
            f"    --disease-weight {args.disease_weight} \\\n"
            f"    --beta {args.beta} \\\n"
            f"    --kl-annealing-epochs {args.kl_annealing_epochs} \\\n"
            f"    --free-bits {args.free_bits} \\\n"
            f"    --min-observed-phenotypes {args.min_observed_phenotypes} \\\n"
            f"    --gnn-embed-dim {args.gnn_embed_dim} \\\n"
            f"    --device {args.device} \\\n"
            f"    --seed {args.seed} \\\n"
            f"    --data-dir {args.data_dir} \\\n"
            f"    --output-dir checkpoints/ \\\n"
            f"    --phenotype-embeddings {args.phenotype_embeddings} \\\n"
            f"    --disease-embeddings {args.disease_embeddings}"
        )
        verdict["recommendation"] = (
            f"PROCEED TO FULL TRAINING RUN. Suggested command:\n{full_cmd}"
        )

    # Attach key metric values that drove the verdict
    verdict["key_metrics"] = {
        "final_epoch": final.get("epoch"),
        "kl_per_dim": round(kl_per_dim, 6),
        "val_top1_acc": round(top1_acc, 6),
        "val_top5_acc": round(final.get("val_top5_acc", 0.0), 6),
        "recon_slope": round(recon_slope, 8),
        "disease_slope": round(disease_slope, 8),
        "nan_epoch": nan_epoch,
    }

    return verdict


def print_verdict(verdict):
    """Print a visually distinct verdict block to stdout."""
    print("\n" + "=" * 72)
    print("=" * 72)
    print("  DIAGNOSTIC VERDICT")
    print("=" * 72)
    print("=" * 72)

    for cond in verdict["conditions"].values():
        status = cond["status"]
        name = cond["name"]
        if "measured_value" in cond:
            print(
                f"\n  {name}: {status}"
                f"\n    Measured: {cond['measured_value']:.6f}"
                f"\n    Threshold: {cond['threshold']}"
                f" ({cond.get('unit', '')})"
            )
        elif "nan_epoch" in cond:
            detail = (
                f"NaN/Inf detected at epoch {cond['nan_epoch']}"
                if cond["nan_epoch"] is not None
                else "No NaN/Inf detected"
            )
            print(f"\n  {name}: {status}\n    {detail}")
        elif "recon_slope" in cond:
            print(
                f"\n  {name}: {status}"
                f"\n    Recon loss slope  (epochs {cond['epoch_range']}): "
                f"{cond['recon_slope']:+.6f}"
                f"\n    Disease loss slope (epochs {cond['epoch_range']}): "
                f"{cond['disease_slope']:+.6f}"
            )

    print("\n" + "-" * 72)
    print(f"  OVERALL: {verdict['overall']}")
    print(f"\n  {verdict['recommendation']}")
    print("\n" + "=" * 72)
    print("=" * 72 + "\n")


def write_nan_verdict_and_exit(metrics_log, output_dir, args):
    """Handle NaN/Inf: write verdict and exit with code 2."""
    if args.diagnostic_mode:
        verdict = compute_verdict(metrics_log, args)
        print_verdict(verdict)
        with open(str(output_dir / "verdict.json"), "w") as f:
            json.dump(verdict, f, indent=2)
    sys.exit(2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # ===== Data Setup =====
    print("=" * 60)
    print("DATA SETUP")
    print("=" * 60)

    data_dir = args.data_dir
    kg_builder = KnowledgeGraphBuilder(
        hpo_obo_path=f"{data_dir}/hp.obo",
        hpoa_path=f"{data_dir}/phenotype.hpoa",
        genemap_path=(
            f"{data_dir}/genemap2.txt"
            if Path(f"{data_dir}/genemap2.txt").exists()
            else ""
        ),
        gene_pheno_path=(
            f"{data_dir}/genes_to_phenotypes.txt"
            if Path(f"{data_dir}/genes_to_phenotypes.txt").exists()
            else ""
        ),
    )
    kg_data = kg_builder.build()
    disease_pheno_map = kg_builder.get_disease_phenotype_map()
    print(
        f"KG built: {len(kg_builder.phenotype_to_idx)} phenotypes, "
        f"{len(kg_builder.disease_to_idx)} diseases"
    )

    # Load frozen GNN embeddings
    for emb_path in (args.phenotype_embeddings, args.disease_embeddings):
        if not Path(emb_path).exists():
            print(f"FATAL: Embedding file not found: {emb_path}", file=sys.stderr)
            sys.exit(1)

    phenotype_embeddings = torch.load(
        args.phenotype_embeddings, map_location="cpu", weights_only=True
    )
    disease_embeddings = torch.load(
        args.disease_embeddings, map_location="cpu", weights_only=True
    )

    actual_embed_dim = phenotype_embeddings.shape[1]
    if actual_embed_dim != args.gnn_embed_dim:
        print(
            f"WARNING: --gnn-embed-dim={args.gnn_embed_dim} but loaded "
            f"embeddings have dim={actual_embed_dim}. Using actual dimension."
        )
        args.gnn_embed_dim = actual_embed_dim

    print(f"Phenotype embeddings: {phenotype_embeddings.shape}")
    print(f"Disease embeddings:   {disease_embeddings.shape}")

    # Generate synthetic patients
    patient_gen = SyntheticPatientGenerator(
        disease_pheno_map,
        min_phenotypes=args.min_observed_phenotypes,
        n_patients_per_disease=20,
        mask_ratio_range=(0.3, 0.7),
        seed=args.seed,
        phenotype_to_idx=kg_builder.phenotype_to_idx,
    )
    all_patients = patient_gen.generate()

    n = len(all_patients)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train_patients = all_patients[:n_train]
    val_patients = all_patients[n_train : n_train + n_val]
    print(
        f"Generated {n} patients — "
        f"{len(train_patients)} train, {len(val_patients)} val, "
        f"{n - n_train - n_val} test"
    )

    train_dataset = PatientDataset(
        train_patients, phenotype_embeddings,
        kg_builder.phenotype_to_idx, kg_builder.disease_to_idx,
    )
    val_dataset = PatientDataset(
        val_patients, phenotype_embeddings,
        kg_builder.phenotype_to_idx, kg_builder.disease_to_idx,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=patient_collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=patient_collate_fn, num_workers=0,
    )

    # ===== Model Setup =====
    print("=" * 60)
    print("MODEL SETUP")
    print("=" * 60)

    n_phenotypes = len(kg_builder.phenotype_to_idx)
    n_diseases = len(kg_builder.disease_to_idx)

    vae = PartialVAE(
        n_phenotypes=n_phenotypes,
        n_diseases=n_diseases,
        gnn_embed_dim=args.gnn_embed_dim,
        latent_dim=args.latent_dim,
        encoder_hidden=args.encoder_hidden,
        decoder_hidden=args.decoder_hidden,
        beta=args.beta,
        disease_weight=args.disease_weight,
    ).to(device)

    n_params = sum(p.numel() for p in vae.parameters())
    print(
        f"PartialVAE: {n_phenotypes} phenotypes, {n_diseases} diseases, "
        f"{args.latent_dim} latent dims, {n_params:,} parameters"
    )

    optimizer = torch.optim.Adam(vae.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    # ===== Training Loop =====
    print("=" * 60)
    print(f"TRAINING — Diagnostic Run ({args.epochs} epochs)")
    print("=" * 60)

    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    metrics_log = []

    for epoch in range(args.epochs):
        # -- Train --
        train_m, nan_e = run_epoch(
            vae, train_loader, optimizer, device, epoch, args, is_train=True
        )
        if train_m is None:
            print(f"\n*** NaN/Inf DETECTED at epoch {epoch + 1} (training) ***")
            metrics_log.append({"epoch": epoch + 1, "nan_detected": True})
            with open(str(metrics_path), "a") as f:
                f.write(json.dumps(metrics_log[-1]) + "\n")
            write_nan_verdict_and_exit(metrics_log, output_dir, args)

        # -- Validate --
        val_m, nan_e = run_epoch(
            vae, val_loader, None, device, epoch, args, is_train=False
        )
        if val_m is None:
            print(f"\n*** NaN/Inf DETECTED at epoch {epoch + 1} (validation) ***")
            metrics_log.append({"epoch": epoch + 1, "nan_detected": True})
            with open(str(metrics_path), "a") as f:
                f.write(json.dumps(metrics_log[-1]) + "\n")
            write_nan_verdict_and_exit(metrics_log, output_dir, args)

        scheduler.step(val_m["total_loss"])
        cur_lr = optimizer.param_groups[0]["lr"]
        wall_s = time.time() - t_start

        record = {
            "epoch": epoch + 1,
            "train_total_loss": train_m["total_loss"],
            "train_recon_loss": train_m["recon_loss"],
            "train_disease_loss": train_m["disease_loss"],
            "train_kl_raw": train_m["kl_raw"],
            "train_kl_per_dim": train_m["kl_per_dim"],
            "kl_annealing_weight": train_m["kl_annealing_weight"],
            "val_total_loss": val_m["total_loss"],
            "val_recon_loss": val_m["recon_loss"],
            "val_disease_loss": val_m["disease_loss"],
            "val_kl_raw": val_m["kl_raw"],
            "val_kl_per_dim": val_m["kl_per_dim"],
            "val_top1_acc": val_m["top1_acc"],
            "val_top5_acc": val_m["top5_acc"],
            "lr": cur_lr,
            "wall_time_s": round(wall_s, 1),
            "nan_detected": False,
        }
        metrics_log.append(record)

        with open(str(metrics_path), "a") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"Epoch {epoch + 1:3d}/{args.epochs} | "
            f"T: loss={train_m['total_loss']:.4f} "
            f"recon={train_m['recon_loss']:.4f} "
            f"dis={train_m['disease_loss']:.4f} "
            f"kl={train_m['kl_raw']:.4f} "
            f"kl/d={train_m['kl_per_dim']:.4f} "
            f"anneal={train_m['kl_annealing_weight']:.3f} | "
            f"V: loss={val_m['total_loss']:.4f} "
            f"recon={val_m['recon_loss']:.4f} "
            f"dis={val_m['disease_loss']:.4f} "
            f"kl={val_m['kl_raw']:.4f} "
            f"top1={val_m['top1_acc']:.4f} "
            f"top5={val_m['top5_acc']:.4f} | "
            f"lr={cur_lr:.1e} wall={wall_s:.0f}s"
        )

        # Save checkpoints at epoch 10 and final epoch
        if (epoch + 1) == 10 or (epoch + 1) == args.epochs:
            ckpt = output_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            torch.save(vae.state_dict(), str(ckpt))
            print(f"  -> Checkpoint saved: {ckpt}")

    # ===== Verdict =====
    if args.diagnostic_mode:
        verdict = compute_verdict(metrics_log, args)
        print_verdict(verdict)
        verdict_path = output_dir / "verdict.json"
        with open(str(verdict_path), "w") as f:
            json.dump(verdict, f, indent=2)
        print(f"Verdict written to {verdict_path}")

    total_s = time.time() - t_start
    print(f"\nDiagnostic run completed in {total_s:.1f}s ({total_s / 60:.1f} min)")


if __name__ == "__main__":
    main()

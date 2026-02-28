"""
Master Training Script.

Runs all four training phases:
    Phase 1: GNN fine-tuning
    Phase 2: Synthetic data generation
    Phase 3: Partial VAE training
    Phase 4: Group-conditional conformal calibration
"""

import torch
import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activeraredx.data.build_knowledge_graph import KnowledgeGraphBuilder
from activeraredx.models.gnn_encoder import KnowledgeGraphGNN
from activeraredx.models.gnn_loader import load_shepherd_weights
from activeraredx.models.partial_vae import PartialVAE
from training.synthetic_patients import SyntheticPatientGenerator
from training.train_gnn import fine_tune_gnn
from training.train_vae import train_vae
from training.calibrate_conformal import calibrate_conformal


def train_pipeline(args):
    """
    Master training script.

    Usage:
        python training/train_all.py \\
            --data-dir data/ \\
            --output-dir checkpoints/ \\
            --gnn-epochs 50 \\
            --vae-epochs 100 \\
            --device cuda
    """
    device = torch.device(args.device)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ========== PHASE 1: GNN ==========
    print("=" * 60)
    print("PHASE 1: GNN Fine-tuning")
    print("=" * 60)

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

    n_nodes = sum(store.num_nodes or 0 for store in kg_data.node_stores)
    n_edges = sum(store.num_edges or 0 for store in kg_data.edge_stores)
    print(f"KG: {n_nodes} nodes, {n_edges} edges")

    gnn = KnowledgeGraphGNN(
        in_channels=64,
        hidden_channels=128,
        out_channels=64,
        num_layers=3,
        dropout=0.2,
    )

    shepherd_path = f"{args.data_dir}/shepherd/shepherd_checkpoint.pt"
    if Path(shepherd_path).exists():
        gnn = load_shepherd_weights(gnn, shepherd_path, strict=False)
        print("Loaded SHEPHERD pre-trained weights")
    else:
        print("No SHEPHERD weights found, training from random initialization")

    print(f"GNN parameters: {sum(p.numel() for p in gnn.parameters()):,}")

    disease_pheno_map = kg_builder.get_disease_phenotype_map()
    patient_gen = SyntheticPatientGenerator(
        disease_pheno_map, n_patients_per_disease=10, seed=42
    )
    gnn_train_patients = patient_gen.generate()
    print(f"Generated {len(gnn_train_patients)} synthetic patients for GNN training")

    gnn = fine_tune_gnn(
        model=gnn,
        kg_data=kg_data,
        synthetic_patients=gnn_train_patients,
        phenotype_to_idx=kg_builder.phenotype_to_idx,
        disease_to_idx=kg_builder.disease_to_idx,
        epochs=args.gnn_epochs,
        lr=args.gnn_lr,
        device=args.device,
    )

    gnn.eval()
    for param in gnn.parameters():
        param.requires_grad = False

    with torch.no_grad():
        x_dict = {k: v.to(device) for k, v in kg_data.x_dict.items()}
        edge_dict = {k: v.to(device) for k, v in kg_data.edge_index_dict.items()}
        all_embeddings = gnn(x_dict, edge_dict)

    phenotype_embeddings = all_embeddings["phenotype"].cpu()
    disease_embeddings = all_embeddings["disease"].cpu()

    torch.save(gnn.state_dict(), f"{args.output_dir}/gnn_finetuned.pt")
    torch.save(phenotype_embeddings, f"{args.output_dir}/phenotype_embeddings.pt")
    torch.save(disease_embeddings, f"{args.output_dir}/disease_embeddings.pt")
    print("PHASE 1 complete. GNN embeddings saved.")

    # ========== PHASE 2: Synthetic Data ==========
    print("=" * 60)
    print("PHASE 2: Synthetic Patient Generation")
    print("=" * 60)

    patient_gen_vae = SyntheticPatientGenerator(
        disease_pheno_map,
        n_patients_per_disease=20,
        mask_ratio_range=(0.3, 0.7),
        seed=43,
    )
    all_patients = patient_gen_vae.generate()
    print(f"Generated {len(all_patients)} synthetic patients for VAE training")

    n = len(all_patients)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train_patients = all_patients[:n_train]
    val_patients = all_patients[n_train : n_train + n_val]
    test_patients = all_patients[n_train + n_val :]
    print(f"Split: {len(train_patients)} train, {len(val_patients)} val, {len(test_patients)} test")
    print("PHASE 2 complete.")

    # ========== PHASE 3: Partial VAE ==========
    print("=" * 60)
    print("PHASE 3: Partial VAE Training")
    print("=" * 60)

    n_phenotypes = len(kg_builder.phenotype_to_idx)
    n_diseases = len(kg_builder.disease_to_idx)

    vae = PartialVAE(
        n_phenotypes=n_phenotypes,
        n_diseases=n_diseases,
        gnn_embed_dim=64,
        latent_dim=32,
        encoder_hidden=128,
        decoder_hidden=256,
        beta=1.0,
        disease_weight=5.0,
    )

    vae = train_vae(
        vae=vae,
        train_patients=train_patients,
        val_patients=val_patients,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=kg_builder.phenotype_to_idx,
        disease_to_idx=kg_builder.disease_to_idx,
        epochs=args.vae_epochs,
        lr=args.vae_lr,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )
    print("PHASE 3 complete. VAE trained.")

    # ========== PHASE 4: Group-Conditional Conformal Calibration ==========
    print("=" * 60)
    print("PHASE 4: Group-Conditional Conformal Calibration")
    print("=" * 60)

    calibration_cases = []
    for patient in test_patients:
        calibration_cases.append({
            "hpo_terms": patient["observed_phenotypes"],
            "true_disease_index": kg_builder.disease_to_idx.get(
                patient["disease_id"], 0
            ),
        })

    calibrate_conformal(
        vae=vae,
        calibration_cases=calibration_cases,
        phenotype_embeddings=phenotype_embeddings,
        phenotype_to_idx=kg_builder.phenotype_to_idx,
        output_dir=args.output_dir,
        device=args.device,
    )
    print("PHASE 4 complete.")

    print("=" * 60)
    print("ALL PHASES COMPLETE")
    print(f"Checkpoints saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ActiveRareDx Training Pipeline")
    parser.add_argument("--data-dir", type=str, default="data/")
    parser.add_argument("--output-dir", type=str, default="checkpoints/")
    parser.add_argument("--gnn-epochs", type=int, default=50)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gnn-lr", type=float, default=1e-4)
    parser.add_argument("--vae-lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    train_pipeline(args)

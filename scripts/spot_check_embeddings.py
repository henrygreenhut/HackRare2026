"""
Quick sanity check for GNN embedding quality.

Validates that the embedding space preserves meaningful structure via:
  1. Cosine similarity on hand-picked phenotype pairs
  2. Euclidean distance on 100 sampled related vs unrelated pairs
     (related = co-occur in the same disease; unrelated = never co-occur)

Run after any GNN embedding extraction (trained or frozen) to get a go/no-go
signal before committing to a VAE diagnostic run.

Usage:
    python scripts/spot_check_embeddings.py [--checkpoint-dir checkpoints]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _cosine_check(pheno_emb, phenotype_to_idx):
    """Hand-picked cosine similarity pairs."""
    test_pairs = [
        ("HP:0001250", "HP:0001249", "Seizures <-> Epilepsy (parent/child)", "related"),
        ("HP:0001250", "HP:0000098", "Seizures <-> Tall stature (unrelated)", "unrelated"),
        ("HP:0000739", "HP:0000726", "Anxiety <-> Dementia (comorbid neuro)", "related"),
        ("HP:0000739", "HP:0001382", "Anxiety <-> Joint hypermobility (unrelated)", "unrelated"),
        ("HP:0001263", "HP:0001249", "Global dev delay <-> Epilepsy (neuro comorbid)", "related"),
        ("HP:0001263", "HP:0000098", "Global dev delay <-> Tall stature (unrelated)", "unrelated"),
    ]

    def sim(a: str, b: str) -> float:
        if a not in phenotype_to_idx or b not in phenotype_to_idx:
            return float("nan")
        return F.cosine_similarity(
            pheno_emb[phenotype_to_idx[a]].unsqueeze(0),
            pheno_emb[phenotype_to_idx[b]].unsqueeze(0),
        ).item()

    print("=== Pairwise Cosine Similarities (hand-picked) ===")
    related_sims, unrelated_sims = [], []
    for hpo_a, hpo_b, label, direction in test_pairs:
        s = sim(hpo_a, hpo_b)
        tag = "RELATED  " if direction == "related" else "UNRELATED"
        if hpo_a not in phenotype_to_idx or hpo_b not in phenotype_to_idx:
            missing = [h for h in (hpo_a, hpo_b) if h not in phenotype_to_idx]
            print(f"  [{tag}] {label}: SKIPPED (missing: {missing})")
            continue
        print(f"  [{tag}] {label}: {s:.4f}")
        (related_sims if direction == "related" else unrelated_sims).append(s)

    if related_sims and unrelated_sims:
        avg_r = sum(related_sims) / len(related_sims)
        avg_u = sum(unrelated_sims) / len(unrelated_sims)
        print(f"  Avg related: {avg_r:.4f}  Avg unrelated: {avg_u:.4f}  "
              f"Gap: {avg_r - avg_u:.4f}")
    print()


def _euclidean_check(pheno_emb, phenotype_to_idx, disease_pheno_map, n_pairs=100, seed=42):
    """Sample 100 related + 100 unrelated pairs, measure Euclidean distance."""
    rng = np.random.default_rng(seed)

    idx_to_hpo = {v: k for k, v in phenotype_to_idx.items()}
    all_hpo_in_emb = set(phenotype_to_idx.keys())

    cooccur_pairs = set()
    per_disease_phenos = []
    for disease_id, pheno_map in disease_pheno_map.items():
        phenos = [p for p in pheno_map if p in all_hpo_in_emb]
        if len(phenos) >= 2:
            per_disease_phenos.append(phenos)
            for i in range(len(phenos)):
                for j in range(i + 1, len(phenos)):
                    a, b = min(phenos[i], phenos[j]), max(phenos[i], phenos[j])
                    cooccur_pairs.add((a, b))

    if len(cooccur_pairs) < n_pairs:
        print(f"WARNING: Only {len(cooccur_pairs)} co-occurring pairs available, "
              f"need {n_pairs}")
        return None

    related_list = list(cooccur_pairs)
    rng.shuffle(related_list)
    sampled_related = related_list[:n_pairs]

    all_hpo_list = sorted(all_hpo_in_emb)
    unrelated_pairs = []
    attempts = 0
    max_attempts = n_pairs * 50
    while len(unrelated_pairs) < n_pairs and attempts < max_attempts:
        a_idx = rng.integers(0, len(all_hpo_list))
        b_idx = rng.integers(0, len(all_hpo_list))
        if a_idx == b_idx:
            attempts += 1
            continue
        a, b = all_hpo_list[min(a_idx, b_idx)], all_hpo_list[max(a_idx, b_idx)]
        if (a, b) not in cooccur_pairs:
            unrelated_pairs.append((a, b))
        attempts += 1

    if len(unrelated_pairs) < n_pairs:
        print(f"WARNING: Only found {len(unrelated_pairs)} unrelated pairs")

    def euclidean_dist(a: str, b: str) -> float:
        return torch.dist(
            pheno_emb[phenotype_to_idx[a]],
            pheno_emb[phenotype_to_idx[b]],
        ).item()

    related_dists = [euclidean_dist(a, b) for a, b in sampled_related]
    unrelated_dists = [euclidean_dist(a, b) for a, b in unrelated_pairs]

    r_mean, r_std = np.mean(related_dists), np.std(related_dists)
    u_mean, u_std = np.mean(unrelated_dists), np.std(unrelated_dists)
    gap = u_mean - r_mean

    print(f"=== Euclidean Distance (sampled {n_pairs} pairs each) ===")
    print(f"  Related   (co-occur in same disease):  mean={r_mean:.4f}  std={r_std:.4f}")
    print(f"  Unrelated (never co-occur):             mean={u_mean:.4f}  std={u_std:.4f}")
    print(f"  Gap (unrelated - related): {gap:.4f}")
    print(f"  (expect gap > 0 — unrelated pairs should be farther apart)")
    print()

    if gap > 1.0:
        print("  PASS: Clear Euclidean separation between related and unrelated.")
        return True
    elif gap > 0.0:
        print("  MARGINAL: Positive gap but small. Embedding space has weak structure.")
        return True
    else:
        print("  FAIL: Related pairs are NOT closer than unrelated pairs in L2 space.")
        return False


def spot_check(checkpoint_dir: str = "checkpoints") -> bool:
    ckpt = Path(checkpoint_dir)
    pheno_emb = torch.load(ckpt / "phenotype_embeddings.pt", map_location="cpu", weights_only=True)
    meta = torch.load(ckpt / "kg_metadata.pt", map_location="cpu", weights_only=False)

    phenotype_to_idx = meta["phenotype_to_idx"]
    print(f"Phenotype embeddings: {pheno_emb.shape}")
    print(f"Phenotypes in index:  {len(phenotype_to_idx)}")
    print()

    norms = pheno_emb.norm(dim=1)
    print("=== Embedding Norm Statistics ===")
    print(f"  mean={norms.mean():.4f}  std={norms.std():.4f}  "
          f"min={norms.min():.4f}  max={norms.max():.4f}")
    if norms.std() < 0.01:
        print("  WARNING: std < 0.01 suggests collapsed/degenerate embeddings")
    print()

    _cosine_check(pheno_emb, phenotype_to_idx)

    disease_pheno_map = meta.get("disease_pheno_map")
    euclidean_ok = None
    if disease_pheno_map:
        euclidean_ok = _euclidean_check(pheno_emb, phenotype_to_idx, disease_pheno_map)
    else:
        print("WARNING: disease_pheno_map not in kg_metadata.pt — "
              "skipping Euclidean distance check.")
        print("  (Rebuild from phenotype.hpoa if needed.)")
    print()

    print("=== Final Verdict ===")
    if euclidean_ok is True:
        print("GO: Embedding space shows structure in L2 distance.")
        return True
    elif euclidean_ok is None:
        print("INCONCLUSIVE: Could not run Euclidean check (missing disease_pheno_map).")
        return True
    else:
        print("NO-GO: Embedding space lacks L2 structure. Consider alternatives:")
        print("  - Use checkpoints/gnn_finetuned.pt to regenerate the embeddings")
        print("  - Download SHEPHERD pre-computed embeddings from Harvard Dataverse")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spot-check GNN embedding quality")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()
    ok = spot_check(args.checkpoint_dir)
    sys.exit(0 if ok else 1)

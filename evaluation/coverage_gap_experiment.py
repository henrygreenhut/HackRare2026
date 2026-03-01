"""
Coverage Gap Experiment (Equity Demo 1).

Compares standard RAPS (one threshold for everyone) vs. group-conditional
RAPS (our approach). Stratifies by phenotype count to show that standard
conformal under-covers sparse patients.
"""

import argparse
import json
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F


def coverage_gap_experiment(
    vae,
    conformal_equitable,
    conformal_standard,
    re_computer,
    test_cases: list,
    phenotype_embeddings: torch.Tensor,
    phenotype_to_idx: dict,
    device: str = "cpu",
):
    """
    Show that standard conformal UNDER-COVERS sparse patients
    while our equitable version maintains coverage across all groups.
    """
    results = {"standard": {}, "equitable": {}}

    for case in test_cases:
        hpo_terms = case.get("hpo_terms", case.get("observed_phenotypes", []))
        n_hpo = len(hpo_terms)
        true_idx = case.get("true_disease_index", 0)

        obs_indices = [phenotype_to_idx[p] for p in hpo_terms if p in phenotype_to_idx]
        if not obs_indices:
            continue

        obs_emb = phenotype_embeddings[obs_indices].unsqueeze(0).to(device)
        obs_val = torch.ones(1, len(obs_indices), 1).to(device)
        obs_mask = torch.ones(1, len(obs_indices)).to(device)

        with torch.no_grad():
            outputs = vae(obs_emb, obs_val, obs_mask)
            disease_probs = F.softmax(outputs["disease_logits"], dim=-1).squeeze(0).cpu().numpy()

        re_result = re_computer.compute(obs_emb, obs_val, obs_mask)
        re = re_result["reconstruction_entropy"]

        std_set = conformal_standard.predict_set(disease_probs, n_observed=99)
        std_covered = true_idx in std_set["prediction_set_indices"]

        eq_set = conformal_equitable.predict_set(disease_probs, n_observed=n_hpo)
        eq_covered = true_idx in eq_set["prediction_set_indices"]

        if n_hpo <= 3:
            bin_name = "1-3 HPO (sparse)"
        elif n_hpo <= 6:
            bin_name = "4-6 HPO"
        elif n_hpo <= 10:
            bin_name = "7-10 HPO"
        else:
            bin_name = "11+ HPO (rich)"

        for method, covered, pred_set in [
            ("standard", std_covered, std_set),
            ("equitable", eq_covered, eq_set),
        ]:
            if bin_name not in results[method]:
                results[method][bin_name] = {"covered": 0, "total": 0, "set_sizes": []}
            results[method][bin_name]["total"] += 1
            results[method][bin_name]["covered"] += int(covered)
            results[method][bin_name]["set_sizes"].append(pred_set["set_size"])

    print(f"{'Group':<20} {'Std Cov':>8} {'Std |S|':>8} {'Eq Cov':>8} {'Eq |S|':>8}")
    print("-" * 55)
    for bin_name in sorted(results["standard"].keys()):
        std = results["standard"][bin_name]
        eq = results["equitable"][bin_name]
        std_cov = std["covered"] / max(std["total"], 1)
        eq_cov = eq["covered"] / max(eq["total"], 1)
        print(
            f"{bin_name:<20} "
            f"{std_cov:>7.0%} "
            f"{np.mean(std['set_sizes']):>8.1f} "
            f"{eq_cov:>7.0%} "
            f"{np.mean(eq['set_sizes']):>8.1f}"
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--output", default="evaluation/results/coverage_gap.json")
    args = parser.parse_args()

    print("Coverage Gap Experiment")
    print("Load models and run experiment here...")
    print(f"Checkpoints: {args.checkpoint_dir}")
    print(f"Output: {args.output}")

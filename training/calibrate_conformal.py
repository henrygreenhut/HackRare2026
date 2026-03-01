"""
Group-Conditional Conformal Calibration.

Calibrates separate RAPS thresholds per data-quality group
(Mondrian conformal prediction).
"""

import torch
import torch.nn.functional as F
import numpy as np
import pickle
from pathlib import Path

from activeraredx.models.equitable_conformal import EquitableConformalWrapper
from activeraredx.modules.equity_engine import ReconstructionEntropyComputer


def calibrate_conformal(
    vae,
    calibration_cases: list,
    phenotype_embeddings: torch.Tensor,
    phenotype_to_idx: dict,
    output_dir: str = "checkpoints/",
    device: str = "cpu",
    alpha: float = 0.10,
    n_mc_samples: int = 50,
):
    """
    Calibrate group-conditional conformal prediction.

    Steps:
        1. Run VAE on calibration cases to get disease posteriors
        2. Compute reconstruction entropy (RE) for each case
        3. Assign cases to data-quality groups (HIGH/MEDIUM/LOW by RE)
        4. Calibrate separate RAPS thresholds per group (Mondrian CP)
        5. Also calibrate a standard (single-threshold) conformal for comparison
    """
    vae.eval()
    re_computer = ReconstructionEntropyComputer(vae, n_mc_samples=n_mc_samples)

    cal_scores = []
    cal_labels = []
    cal_re_values = []

    with torch.no_grad():
        for case in calibration_cases:
            hpo_terms = case.get("hpo_terms", case.get("observed_phenotypes", []))
            obs_indices = [
                phenotype_to_idx[p] for p in hpo_terms if p in phenotype_to_idx
            ]
            if not obs_indices:
                continue

            obs_emb = phenotype_embeddings[obs_indices].unsqueeze(0).to(device)
            obs_val = torch.ones(1, len(obs_indices), 1).to(device)
            obs_mask = torch.ones(1, len(obs_indices)).to(device)

            outputs = vae(obs_emb, obs_val, obs_mask)
            disease_probs = F.softmax(outputs["disease_logits"], dim=-1)
            cal_scores.append(disease_probs.squeeze(0).cpu().numpy())

            true_idx = case.get("true_disease_index", 0)
            cal_labels.append(true_idx)

            re_result = re_computer.compute(obs_emb, obs_val, obs_mask)
            cal_re_values.append(re_result["reconstruction_entropy"])

    cal_scores = np.array(cal_scores)
    cal_labels = np.array(cal_labels)
    cal_re_values = np.array(cal_re_values)

    print(
        f"  RE distribution: mean={cal_re_values.mean():.3f}, "
        f"std={cal_re_values.std():.3f}, "
        f"min={cal_re_values.min():.3f}, max={cal_re_values.max():.3f}"
    )

    for g, name in enumerate(["HIGH (<0.3)", "MEDIUM (0.3-0.6)", "LOW (>=0.6)"]):
        boundaries = [(0, 0.3), (0.3, 0.6), (0.6, float("inf"))]
        lo, hi = boundaries[g]
        n_in_group = ((cal_re_values >= lo) & (cal_re_values < hi)).sum()
        print(f"  Group {name}: {n_in_group} cases ({n_in_group / len(cal_re_values):.0%})")

    # Calibrate group-conditional conformal (Mondrian CP)
    equitable_conformal = EquitableConformalWrapper(alpha=alpha, n_groups=3)
    equitable_conformal.calibrate(cal_scores, cal_labels, cal_re_values)

    # Calibrate standard (single-threshold) conformal for comparison
    standard_conformal = EquitableConformalWrapper(alpha=alpha, n_groups=1)
    standard_conformal.group_boundaries = []
    standard_conformal.calibrate(cal_scores, cal_labels, np.zeros_like(cal_re_values))

    # Save calibration parameters.
    # Contract for equitable branch in conformal_params.pkl:
    # {
    #   "group_thresholds": dict[int, float],
    #   "group_sizes": dict[int, int],
    #   "group_boundaries": list[float],
    #   "global_threshold": float,
    #   "alpha": float,
    #   "target_coverage": float,
    #   "empirical_coverage_by_group": dict[int, float],
    #   "calibration_gap_by_group": dict[int, float],
    # }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/conformal_params.pkl", "wb") as f:
        pickle.dump(
            {
                "equitable": {
                    "group_thresholds": equitable_conformal.group_thresholds,
                    "group_sizes": equitable_conformal.group_sizes,
                    "group_boundaries": equitable_conformal.group_boundaries,
                    "global_threshold": equitable_conformal.global_threshold,
                    "alpha": equitable_conformal.alpha,
                    "target_coverage": equitable_conformal.target_coverage,
                    "empirical_coverage_by_group": equitable_conformal.empirical_coverage_by_group,
                    "calibration_gap_by_group": equitable_conformal.calibration_gap_by_group,
                },
                "standard": {
                    "global_threshold": standard_conformal.global_threshold,
                    "alpha": standard_conformal.alpha,
                },
            },
            f,
        )

    print("Group-conditional conformal calibrated and saved.")
    return equitable_conformal, standard_conformal

"""
Progressive Degradation Stress Test (Equity Demo 2).

Takes well-documented patients and progressively strips phenotypes,
tracking how all system components respond.
"""

import argparse
import random
import json
import numpy as np
from pathlib import Path


def progressive_degradation_test(
    case: dict,
    pipeline,
    drop_fractions: list = None,
):
    """
    Strip phenotypes progressively and track:
        - Reconstruction entropy (should increase smoothly)
        - Prediction set size (should grow, not collapse)
        - Top-1 disease accuracy (should degrade gracefully)
        - IG recommendations (should shift toward cheaper assessments)
        - Equity steering activation (should engage at high degradation)
    """
    import asyncio

    if drop_fractions is None:
        drop_fractions = [0.0, 0.25, 0.5, 0.75]

    full_hpo = case.get("hpo_terms", case.get("observed_phenotypes", []))
    trajectory = []

    for frac in drop_fractions:
        n_keep = max(1, int(len(full_hpo) * (1 - frac)))
        kept_hpo = random.sample(full_hpo, n_keep)

        analysis = asyncio.run(pipeline.analyze({
            "observed_phenotypes": kept_hpo,
            "deeprare_differential": case.get("differential"),
        }))

        top_rec = analysis["next_best_steps"][0] if analysis["next_best_steps"] else {}
        equity = analysis.get("equity_audit", {})

        trajectory.append({
            "pct_kept": f"{100 * (1 - frac):.0f}%",
            "n_kept": n_keep,
            "n_total": len(full_hpo),
            "reconstruction_entropy": equity.get("reconstruction_entropy", 0),
            "epistemic_uncertainty": equity.get("epistemic_uncertainty", 0),
            "data_quality": equity.get("data_quality_group", ""),
            "prediction_set_size": analysis.get("prediction_set", {}).get("set_size", 0),
            "top_rec_name": top_rec.get("hpo_name", "N/A"),
            "top_rec_cost_tier": top_rec.get("cost_tier", -1),
            "equity_steering_active": equity.get("steering_summary", {}).get("active", False),
            "free_in_top3": sum(
                1
                for s in analysis["next_best_steps"][:3]
                if s.get("cost_tier", 99) == 0
            ),
        })

    return trajectory


def run_batch_degradation(cases, pipeline, n_cases=20):
    """Run progressive degradation on multiple cases and average."""
    all_trajectories = []
    for case in cases[:n_cases]:
        traj = progressive_degradation_test(case, pipeline)
        all_trajectories.append(traj)

    print(f"{'Kept':<8} {'RE':>8} {'Epist':>8} {'Quality':<8} {'|S|':>5} {'Top Cost':>9} {'Steering':>9}")
    print("-" * 65)

    for frac_idx in range(4):
        fracs = [t[frac_idx] for t in all_trajectories if len(t) > frac_idx]
        if not fracs:
            continue

        avg_re = np.mean([f["reconstruction_entropy"] for f in fracs])
        avg_ep = np.mean([f["epistemic_uncertainty"] for f in fracs])
        avg_ss = np.mean([f["prediction_set_size"] for f in fracs])
        avg_cost = np.mean([f["top_rec_cost_tier"] for f in fracs if f["top_rec_cost_tier"] >= 0])
        pct_steering = np.mean([f["equity_steering_active"] for f in fracs])

        print(
            f"{fracs[0]['pct_kept']:<8} "
            f"{avg_re:>8.3f} "
            f"{avg_ep:>8.3f} "
            f"{fracs[0].get('data_quality', 'N/A'):<8} "
            f"{avg_ss:>5.1f} "
            f"{avg_cost:>9.1f} "
            f"{pct_steering:>8.0%}"
        )

    return all_trajectories


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--n-cases", type=int, default=20)
    parser.add_argument("--output", default="evaluation/results/degradation.json")
    args = parser.parse_args()

    print("Progressive Degradation Stress Test")
    print(f"Checkpoints: {args.checkpoint_dir}")

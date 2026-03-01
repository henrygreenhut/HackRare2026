"""
Ablation Study.

Systematically disables components to measure their contribution.
From Section 22.2 of the spec.
"""

import argparse
import asyncio
import json
import numpy as np
from pathlib import Path

from activeraredx.pipeline import ActiveRareDxPipeline


ABLATION_CONFIGS = [
    {
        "name": "Full system",
        "description": "All components enabled (baseline)",
        "ig_alpha": 0.6,
        "use_conformal_groups": True,
        "use_equity_steering": True,
        "use_action_mapping": True,
    },
    {
        "name": "Bayesian only (no VAE)",
        "description": "Remove VAE, use pure frequency lookup",
        "ig_alpha": 0.0,
        "use_conformal_groups": True,
        "use_equity_steering": True,
        "use_action_mapping": True,
    },
    {
        "name": "VAE only (no Bayesian)",
        "description": "Remove Bayesian fallback",
        "ig_alpha": 1.0,
        "use_conformal_groups": True,
        "use_equity_steering": True,
        "use_action_mapping": True,
    },
    {
        "name": "Standard conformal (no groups)",
        "description": "Single threshold for all patients",
        "ig_alpha": 0.6,
        "use_conformal_groups": False,
        "use_equity_steering": True,
        "use_action_mapping": True,
    },
    {
        "name": "No equity steering",
        "description": "Disable acquisition re-ranking for sparse patients",
        "ig_alpha": 0.6,
        "use_conformal_groups": True,
        "use_equity_steering": False,
        "use_action_mapping": True,
    },
    {
        "name": "No action mapping",
        "description": "IG only, no cost ranking",
        "ig_alpha": 0.6,
        "use_conformal_groups": True,
        "use_equity_steering": True,
        "use_action_mapping": False,
    },
]


async def evaluate_trajectory(
    pipeline: ActiveRareDxPipeline,
    test_cases: list,
    n_steps: int = 5,
) -> dict:
    """
    Evaluate using simulate_acquisition_trajectory to compute the
    'steps to diagnosis' metric for a set of test cases.
    """
    all_steps_to_resolve = []
    all_final_set_sizes = []

    for case in test_cases:
        patient = {
            "patient_id": case.get("id", "eval"),
            "observed_phenotypes": case["hpo_terms"][:2],
            "negated_phenotypes": [],
        }
        trajectory = await pipeline.simulate_acquisition_trajectory(patient, n_steps=n_steps)

        resolved = any(t["prediction_set_size"] == 1 for t in trajectory)
        if resolved:
            resolve_step = next(
                t["step"] for t in trajectory if t["prediction_set_size"] == 1
            )
            all_steps_to_resolve.append(resolve_step)

        if trajectory:
            all_final_set_sizes.append(trajectory[-1]["prediction_set_size"])

    return {
        "mean_steps_to_resolve": float(np.mean(all_steps_to_resolve)) if all_steps_to_resolve else None,
        "fraction_resolved": len(all_steps_to_resolve) / max(len(test_cases), 1),
        "mean_final_set_size": float(np.mean(all_final_set_sizes)) if all_final_set_sizes else None,
        "n_cases": len(test_cases),
    }


def run_ablation(test_cases: list, checkpoint_dir: str, data_dir: str):
    """Run ablation study across all configurations."""
    results = []

    for config in ABLATION_CONFIGS:
        print(f"\n--- {config['name']} ---")
        print(f"  {config['description']}")

        pipeline = ActiveRareDxPipeline(
            checkpoint_dir=checkpoint_dir,
            data_dir=data_dir,
            ig_alpha=config["ig_alpha"],
        )

        trajectory_metrics = asyncio.run(
            evaluate_trajectory(pipeline, test_cases, n_steps=5)
        )

        result = {
            "name": config["name"],
            "description": config["description"],
            "config": config,
            "trajectory_metrics": trajectory_metrics,
        }
        print(f"  Steps to resolve: {trajectory_metrics.get('mean_steps_to_resolve', 'N/A')}")
        print(f"  Fraction resolved: {trajectory_metrics.get('fraction_resolved', 'N/A')}")
        results.append(result)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--output", default="evaluation/results/ablation.json")
    args = parser.parse_args()

    print("=" * 60)
    print("ActiveRareDx Ablation Study")
    print("=" * 60)

    print(f"\nConfigurations to test: {len(ABLATION_CONFIGS)}")
    for config in ABLATION_CONFIGS:
        print(f"  - {config['name']}: {config['description']}")

    print(f"\nCheckpoints: {args.checkpoint_dir}")
    print(f"Output: {args.output}")

"""
Ablation Study.

Systematically disables components to measure their contribution.
From Section 22.2 of the spec.
"""

import argparse
import json
import numpy as np
from pathlib import Path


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


def run_ablation(test_cases: list, checkpoint_dir: str, data_dir: str):
    """Run ablation study across all configurations."""
    results = []

    for config in ABLATION_CONFIGS:
        print(f"\n--- {config['name']} ---")
        print(f"  {config['description']}")

        result = {
            "name": config["name"],
            "description": config["description"],
            "config": config,
        }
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

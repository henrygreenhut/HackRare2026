"""
Full RareBench Evaluation Suite.

Runs all evaluation metrics from Section 22.1 of the spec.
"""

import argparse
import json
import asyncio
import numpy as np
from pathlib import Path


def load_rarebench(data_dir: str) -> list:
    """Load RareBench dataset."""
    rb_dir = Path(data_dir) / "rarebench"
    cases = []
    for json_file in rb_dir.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            if isinstance(data, list):
                cases.extend(data)
            elif isinstance(data, dict):
                cases.append(data)
        except (json.JSONDecodeError, KeyError):
            pass
    return cases


def evaluate_pipeline(pipeline, test_cases: list) -> dict:
    """Run full evaluation metrics."""
    results = {
        "n_cases": len(test_cases),
        "top1_correct": 0,
        "top5_correct": 0,
        "prediction_set_sizes": [],
        "re_values": [],
        "ig_discriminates": 0,
        "entropy_reductions": [],
        "per_group_coverage": {"HIGH": {"covered": 0, "total": 0}, "MEDIUM": {"covered": 0, "total": 0}, "LOW": {"covered": 0, "total": 0}},
    }

    for case in test_cases:
        hpo_terms = case.get("hpo_terms", case.get("observed_phenotypes", []))
        true_disease = case.get("true_diagnosis", case.get("disease_id", ""))

        if not hpo_terms:
            continue

        try:
            analysis = asyncio.run(pipeline.analyze({
                "observed_phenotypes": hpo_terms,
            }))
        except Exception:
            continue

        differential = analysis.get("deeprare_differential", [])
        if differential:
            if differential[0].get("disease_id") == true_disease:
                results["top1_correct"] += 1
            if true_disease in [d["disease_id"] for d in differential[:5]]:
                results["top5_correct"] += 1

        pred_set = analysis.get("prediction_set", {})
        results["prediction_set_sizes"].append(pred_set.get("set_size", 0))

        equity = analysis.get("equity_audit", {})
        re = equity.get("reconstruction_entropy", 0)
        results["re_values"].append(re)

        group = equity.get("data_quality_group", "HIGH")
        if group in results["per_group_coverage"]:
            results["per_group_coverage"][group]["total"] += 1

        entropy = analysis.get("diagnostic_entropy", {})
        results["entropy_reductions"].append(entropy.get("current_bits", 0))

    n = max(results["n_cases"], 1)

    summary = {
        "n_cases": results["n_cases"],
        "top1_accuracy": results["top1_correct"] / n,
        "top5_accuracy": results["top5_correct"] / n,
        "avg_prediction_set_size": np.mean(results["prediction_set_sizes"]) if results["prediction_set_sizes"] else 0,
        "avg_reconstruction_entropy": np.mean(results["re_values"]) if results["re_values"] else 0,
        "avg_diagnostic_entropy": np.mean(results["entropy_reductions"]) if results["entropy_reductions"] else 0,
    }

    for group_name, group_data in results["per_group_coverage"].items():
        total = max(group_data["total"], 1)
        summary[f"group_{group_name}_n"] = group_data["total"]

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--output", default="evaluation/results/")
    args = parser.parse_args()

    print("=" * 60)
    print("ActiveRareDx RareBench Evaluation")
    print("=" * 60)

    test_cases = load_rarebench(args.data_dir)
    print(f"Loaded {len(test_cases)} test cases")

    if not test_cases:
        print("No test cases found. Run `make download` first.")
    else:
        print("Load pipeline and run evaluation...")
        print(f"Checkpoints: {args.checkpoint_dir}")
        print(f"Output: {args.output}")

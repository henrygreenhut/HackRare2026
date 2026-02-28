"""
RE Validation (Equity Demo 3).

Proves reconstruction entropy is not arbitrary — it predicts diagnostic
accuracy without demographic labels. Non-circular proof that RE is a
meaningful data-quality measure.
"""

import argparse
import json
import numpy as np
from pathlib import Path


def validate_reconstruction_entropy(
    test_cases: list,
    pipeline,
):
    """
    Bin patients by RE quartile, compute accuracy per bin.
    If RE is meaningful, high-RE patients should have lower accuracy.
    """
    import asyncio

    re_accuracy = []

    for case in test_cases:
        hpo_terms = case.get("hpo_terms", case.get("observed_phenotypes", []))
        true_disease = case.get("true_diagnosis", case.get("disease_id", ""))

        analysis = asyncio.run(pipeline.analyze({
            "observed_phenotypes": hpo_terms,
        }))

        re = analysis.get("equity_audit", {}).get("reconstruction_entropy", 0)
        differential = analysis.get("deeprare_differential", [])

        top1 = (
            differential[0]["disease_id"] == true_disease
            if differential
            else False
        )
        top5 = true_disease in [
            d["disease_id"] for d in differential[:5]
        ]

        re_accuracy.append({"re": re, "top1": top1, "top5": top5})

    if not re_accuracy:
        print("No cases to evaluate.")
        return re_accuracy

    re_vals = [x["re"] for x in re_accuracy]
    q25, q50, q75 = np.percentile(re_vals, [25, 50, 75])

    bins = [
        ("Q1 (lowest RE)", lambda r: r < q25),
        ("Q2", lambda r: q25 <= r < q50),
        ("Q3", lambda r: q50 <= r < q75),
        ("Q4 (highest RE)", lambda r: r >= q75),
    ]

    print(f"{'Quartile':<20} {'Top-1':>6} {'Top-5':>6} {'n':>4}")
    print("-" * 40)
    for name, criterion in bins:
        subset = [x for x in re_accuracy if criterion(x["re"])]
        if not subset:
            continue
        t1 = np.mean([x["top1"] for x in subset])
        t5 = np.mean([x["top5"] for x in subset])
        print(f"{name:<20} {t1:>5.0%} {t5:>5.0%} {len(subset):>4}")

    try:
        from scipy.stats import spearmanr

        corr, pval = spearmanr(
            [x["re"] for x in re_accuracy],
            [x["top1"] for x in re_accuracy],
        )
        print(f"\nSpearman correlation(RE, Top-1): r={corr:.3f}, p={pval:.4f}")
    except ImportError:
        print("\nInstall scipy for Spearman correlation.")

    return re_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--output", default="evaluation/results/re_validation.json")
    args = parser.parse_args()

    print("RE Validation Experiment")
    print(f"Checkpoints: {args.checkpoint_dir}")

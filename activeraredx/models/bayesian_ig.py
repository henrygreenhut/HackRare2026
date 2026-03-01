"""
Bayesian Information Gain Engine.

Computes information gain using Bayesian frequency lookups from the HPO
annotation database. Serves as interpretable fallback and blending partner
for the VAE-based IG.
"""

import numpy as np
from typing import Dict, Set


class BayesianInformationGainEngine:
    """
    Compute expected information gain for each unobserved phenotype using
    Bayesian frequency-based approach.

    For each candidate phenotype X_j:
        IG(X_j) = H(D | x_obs) - E_{X_j}[H(D | x_obs, X_j)]

    Where H(D | x_obs) is the current entropy of the disease posterior,
    and the expectation is over possible outcomes of observing X_j.

    Limitation: assumes conditional independence of phenotypes given disease.
    The VAE-based IG captures correlations the Bayesian approach misses.
    """

    def compute_disease_posterior(
        self,
        prior: Dict[str, float],
        likelihoods: Dict[str, Dict[str, float]],
        observed: Set[str],
        negated: Set[str],
    ) -> Dict[str, float]:
        """
        Compute P(disease | observed, negated) via Bayes' rule.

        Args:
            prior: {disease_id: prior_probability}
            likelihoods: {disease_id: {hpo_id: P(hpo | disease)}}
            observed: set of observed HPO IDs
            negated: set of negated HPO IDs
        """
        log_posteriors = {}
        for disease_id, p_disease in prior.items():
            log_p = np.log(p_disease + 1e-10)
            disease_likelihoods = likelihoods.get(disease_id, {})
            for hpo_id in observed:
                p_hpo = disease_likelihoods.get(hpo_id, 0.01)
                log_p += np.log(p_hpo + 1e-10)
            for hpo_id in negated:
                p_hpo = disease_likelihoods.get(hpo_id, 0.01)
                log_p += np.log(1 - p_hpo + 1e-10)
            log_posteriors[disease_id] = log_p

        max_log = max(log_posteriors.values())
        posteriors = {d: np.exp(lp - max_log) for d, lp in log_posteriors.items()}
        total = sum(posteriors.values())
        return {d: p / total for d, p in posteriors.items()}

    def compute_entropy(self, posterior: Dict[str, float]) -> float:
        """Compute Shannon entropy H(D) in bits."""
        probs = np.array(list(posterior.values()))
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    def compute_information_gain(
        self,
        posterior: Dict[str, float],
        likelihoods: Dict[str, Dict[str, float]],
        candidate_hpo_id: str,
    ) -> float:
        """
        Compute expected information gain for a single candidate phenotype.

        IG = H_current - [P(pos) * H_if_positive + P(neg) * H_if_negative]
        """
        h_current = self.compute_entropy(posterior)

        p_positive = sum(
            posterior[d] * likelihoods.get(d, {}).get(candidate_hpo_id, 0.01)
            for d in posterior
        )
        p_negative = 1 - p_positive

        if p_positive < 1e-10 or p_negative < 1e-10:
            return 0.0

        posterior_if_pos = {}
        posterior_if_neg = {}
        for d, p_d in posterior.items():
            p_hpo = likelihoods.get(d, {}).get(candidate_hpo_id, 0.01)
            posterior_if_pos[d] = p_d * p_hpo
            posterior_if_neg[d] = p_d * (1 - p_hpo)

        total_pos = sum(posterior_if_pos.values())
        total_neg = sum(posterior_if_neg.values())
        if total_pos > 0:
            posterior_if_pos = {d: p / total_pos for d, p in posterior_if_pos.items()}
        if total_neg > 0:
            posterior_if_neg = {d: p / total_neg for d, p in posterior_if_neg.items()}

        h_if_pos = self.compute_entropy(posterior_if_pos)
        h_if_neg = self.compute_entropy(posterior_if_neg)

        expected_h = p_positive * h_if_pos + p_negative * h_if_neg
        return h_current - expected_h

    def rank_all_phenotypes(
        self,
        posterior: Dict[str, float],
        likelihoods: Dict[str, Dict[str, float]],
        observed: Set[str],
        negated: Set[str],
        top_k: int = 50,
    ) -> list:
        """Rank all unobserved phenotypes by expected information gain."""
        known = {d: p for d, p in posterior.items() if d in likelihoods and likelihoods[d]}
        if known:
            total = sum(known.values())
            if total > 0:
                posterior = {d: p / total for d, p in known.items()}

        all_phenotypes = set()
        for disease_likes in likelihoods.values():
            all_phenotypes.update(disease_likes.keys())

        candidates = all_phenotypes - observed - negated
        results = []
        for hpo_id in candidates:
            ig = self.compute_information_gain(posterior, likelihoods, hpo_id)
            results.append({"hpo_id": hpo_id, "information_gain": ig})

        results.sort(key=lambda x: x["information_gain"], reverse=True)
        return results[:top_k]

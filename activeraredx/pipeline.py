"""
Main Orchestration Pipeline.

Loads all models and modules, runs the full ActiveRareDx analysis.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import pickle
import obonet
from pathlib import Path
from typing import Optional

from .config import ActiveRareDxConfig
from .models.partial_vae import PartialVAE
from .models.bayesian_ig import BayesianInformationGainEngine
from .models.dual_ig_engine import DualInformationGainEngine
from .models.equitable_conformal import EquitableConformalWrapper
from .modules.phenotype_resolver import PhenotypeProfileResolver
from .modules.action_mapper import ActionMapper
from .modules.reanalysis import ReanalysisTrigger
from .modules.change_mind import WhatWouldChangeMindGenerator
from .modules.equity_engine import ReconstructionEntropyComputer
from .modules.equity_steering import EquityAwareAcquisitionSteerer
from .integrations.deeprare_interface import DeepRareInterface


class ActiveRareDxPipeline:
    """
    Main orchestration pipeline for inference.

    Loads all models and modules, runs the full analysis from
    patient HPO terms + DeepRare differential to next-best-steps,
    prediction sets, equity reports, and WWCMM.
    """

    def __init__(
        self,
        config: Optional[ActiveRareDxConfig] = None,
        checkpoint_dir: str = "checkpoints/",
        data_dir: str = "data/",
        device: str = "cpu",
        confidence_level: float = 0.90,
        cost_sensitivity: float = 0.3,
        ig_alpha: float = 0.6,
    ):
        self.config = config or ActiveRareDxConfig()
        self.device = torch.device(device)
        self.cost_sensitivity = cost_sensitivity
        self._models_loaded = False

        data_path = Path(data_dir)
        ckpt_path = Path(checkpoint_dir)

        # Load phenotype resolver
        hpoa_path = str(data_path / "phenotype.hpoa")
        hpo_obo_path = str(data_path / "hp.obo")
        orphanet_xref_path = str(data_path / "en_product1.xml")

        self.phenotype_resolver = PhenotypeProfileResolver(
            hpoa_path=hpoa_path,
            orphanet_xref_path=orphanet_xref_path,
            hpo_obo_path=hpo_obo_path,
        )

        # Load GNN embeddings (pre-computed)
        pheno_emb_path = ckpt_path / "phenotype_embeddings.pt"
        disease_emb_path = ckpt_path / "disease_embeddings.pt"

        if pheno_emb_path.exists():
            self.phenotype_embeddings = torch.load(
                str(pheno_emb_path), map_location=self.device, weights_only=True
            )
        else:
            n_p = max(self.phenotype_resolver.n_phenotypes, 100)
            self.phenotype_embeddings = torch.randn(n_p, 64).to(self.device)

        if disease_emb_path.exists():
            self.disease_embeddings = torch.load(
                str(disease_emb_path), map_location=self.device, weights_only=True
            )
        else:
            n_d = max(self.phenotype_resolver.n_diseases, 100)
            self.disease_embeddings = torch.randn(n_d, 64).to(self.device)

        # Load Partial VAE
        self.vae = PartialVAE(
            n_phenotypes=self.phenotype_resolver.n_phenotypes,
            n_diseases=self.phenotype_resolver.n_diseases,
            gnn_embed_dim=self.config.model.gnn_out_channels,
            latent_dim=self.config.model.vae_latent_dim,
            encoder_hidden=self.config.model.vae_encoder_hidden,
            decoder_hidden=self.config.model.vae_decoder_hidden,
        )

        vae_path = ckpt_path / "vae_best.pt"
        if vae_path.exists():
            self.vae.load_state_dict(
                torch.load(str(vae_path), map_location=self.device, weights_only=True)
            )
            self._models_loaded = True
        self.vae.to(self.device)
        self.vae.eval()

        # Reconstruction entropy computer
        self.re_computer = ReconstructionEntropyComputer(
            self.vae, n_mc_samples=self.config.model.re_n_mc_samples
        )

        # Load conformal calibration
        conformal_path = ckpt_path / "conformal_params.pkl"
        self.conformal = EquitableConformalWrapper(
            alpha=1 - confidence_level, n_groups=self.config.model.conformal_n_groups
        )
        self.standard_conformal = EquitableConformalWrapper(
            alpha=1 - confidence_level, n_groups=1
        )

        if conformal_path.exists():
            with open(str(conformal_path), "rb") as f:
                cal_params = pickle.load(f)

            eq_params = cal_params.get("equitable", {})
            self.conformal.group_thresholds = eq_params.get("group_thresholds", {})
            self.conformal.group_sizes = eq_params.get("group_sizes", {})
            self.conformal.group_boundaries = eq_params.get("group_boundaries", [0.3, 0.6])
            self.conformal.global_threshold = eq_params.get("global_threshold", 0.9)

            std_params = cal_params.get("standard", {})
            self.standard_conformal.global_threshold = std_params.get("global_threshold", 0.9)
            self.standard_conformal.group_thresholds = {
                0: std_params.get("global_threshold", 0.9)
            }
            self.standard_conformal.group_boundaries = []
        else:
            self.conformal.global_threshold = 0.9
            for g in range(3):
                self.conformal.group_thresholds[g] = 0.9
                self.conformal.group_sizes[g] = 0
            self.standard_conformal.global_threshold = 0.9
            self.standard_conformal.group_thresholds = {0: 0.9}

        # Initialize modules
        self.equity_steerer = EquityAwareAcquisitionSteerer()
        self.action_mapper = ActionMapper(hpo_obo_path if Path(hpo_obo_path).exists() else None)
        self.reanalysis = ReanalysisTrigger(
            str(data_path / "genemap2.txt") if (data_path / "genemap2.txt").exists() else None
        )
        self.bayesian_ig = BayesianInformationGainEngine()
        self.dual_ig = DualInformationGainEngine(self.vae, self.bayesian_ig, alpha=ig_alpha)
        self.wwcmm = WhatWouldChangeMindGenerator(self.vae, self.phenotype_resolver)

        # DeepRare interface — uses live sidecar when DEEPRARE_URL is set
        deeprare_url = os.environ.get("DEEPRARE_URL")
        self.deeprare = DeepRareInterface(
            mock_path=str(data_path / "rarebench"),
            hpoa_path=hpoa_path,
            live_url=deeprare_url,
            resolver=self.phenotype_resolver,
        )

    @property
    def models_loaded(self) -> bool:
        return self._models_loaded

    async def analyze(self, request: dict) -> dict:
        """
        Full analysis pipeline.

        Input: {
            "patient_id": str,
            "observed_phenotypes": list[str],
            "negated_phenotypes": list[str],
            "deeprare_differential": list[dict],
            "prior_genetic_test": dict,
            "settings": dict,
        }
        """
        observed = request["observed_phenotypes"]
        negated = request.get("negated_phenotypes", [])

        # Step 1: Get differential
        deeprare_reasoning = {}
        if request.get("deeprare_differential"):
            differential = request["deeprare_differential"]
        else:
            dr_result = await self.deeprare.diagnose(observed)
            differential = dr_result["differential"]
            deeprare_reasoning = dr_result.get("raw_reasoning", {})

        # Step 2: Resolve phenotype profiles
        profiles = self.phenotype_resolver.resolve(differential, set(observed), set(negated))

        # Step 3: Encode patient through VAE
        obs_indices = [
            self.phenotype_resolver.phenotype_to_idx[p]
            for p in observed
            if p in self.phenotype_resolver.phenotype_to_idx
        ]

        if obs_indices:
            obs_embeddings = self.phenotype_embeddings[obs_indices].unsqueeze(0).to(self.device)
        else:
            obs_embeddings = torch.randn(1, 1, 64).to(self.device)
            obs_indices = [0]

        obs_values = torch.ones(1, len(obs_indices), 1).to(self.device)
        obs_mask = torch.ones(1, len(obs_indices)).to(self.device)

        with torch.no_grad():
            vae_outputs = self.vae(obs_embeddings, obs_values, obs_mask)
            disease_logits = vae_outputs["disease_logits"]
            disease_probs = F.softmax(disease_logits, dim=-1).squeeze(0).cpu().numpy()
            phenotype_probs = vae_outputs["phenotype_recon"].squeeze(0).cpu()

        # Step 4: Blend with DeepRare posteriors
        deeprare_posteriors = {d["disease_id"]: d.get("confidence", 0) for d in differential}
        dr_sum = sum(deeprare_posteriors.values()) or 1.0
        dr_probs = {k: v / dr_sum for k, v in deeprare_posteriors.items()}

        # Step 5: Dual information gain
        ig_rankings = self.dual_ig.rank_acquisitions(
            observed_phenotypes=observed,
            disease_posteriors=dr_probs,
            phenotype_gnn_embeddings=obs_embeddings,
            phenotype_values=obs_values,
            mask=obs_mask,
            all_phenotype_embeddings=self.phenotype_embeddings,
            phenotype_likelihoods=profiles["phenotype_disease_matrix"],
            observed_indices=set(obs_indices),
            idx_to_phenotype=self.phenotype_resolver.idx_to_phenotype,
            phenotype_to_idx=self.phenotype_resolver.phenotype_to_idx,
            top_k=20,
        )

        # Step 6: Map to actions
        for item in ig_rankings:
            action = self.action_mapper.map_phenotype_to_action(item.get("hpo_id", ""))
            item["action"] = action
            item["cost_efficiency"] = self.action_mapper.compute_cost_efficiency(
                item["ig_combined"], action["cost_tier"], self.cost_sensitivity
            )

        ig_rankings.sort(key=lambda x: x["cost_efficiency"], reverse=True)

        # Step 7: Reconstruction entropy (Equity Layer 1)
        re_result = self.re_computer.compute(obs_embeddings, obs_values, obs_mask)
        reconstruction_entropy = re_result["reconstruction_entropy"]

        # Step 8: Group-conditional conformal prediction set (Equity Layer 2)
        prediction_set = self.conformal.predict_set(disease_probs, reconstruction_entropy)

        # Step 9: Equity-aware acquisition steering (Equity Layer 3)
        observed_categories = set()
        for hpo_id in observed:
            cat = self.phenotype_resolver.hpo_category_map.get(hpo_id)
            if cat:
                observed_categories.add(cat)

        all_expected_categories = set()
        for disease in differential:
            disease_id = disease["disease_id"]
            profile = profiles["disease_profiles"].get(disease_id, {})
            for hpo_id in profile:
                cat = self.phenotype_resolver.hpo_category_map.get(hpo_id)
                if cat:
                    all_expected_categories.add(cat)

        ig_rankings = self.equity_steerer.steer(
            ig_rankings=ig_rankings,
            reconstruction_entropy=reconstruction_entropy,
            epistemic_per_phenotype=re_result["per_phenotype_epistemic"],
            observed_categories=observed_categories,
            all_expected_categories=all_expected_categories,
            hpo_category_map=self.phenotype_resolver.hpo_category_map,
            base_cost_sensitivity=self.cost_sensitivity,
        )

        steering_summary = EquityAwareAcquisitionSteerer.summarize_steering(
            ig_rankings, reconstruction_entropy
        )

        # Assemble equity report
        equity_result = {
            **re_result,
            "n_observed": len(observed),
            "n_categories_observed": len(observed_categories),
            "n_categories_expected": len(all_expected_categories),
            "missing_categories": sorted(all_expected_categories - observed_categories),
            "steering_summary": steering_summary,
            "conformal_coverage_report": self.conformal.get_coverage_report(),
        }

        # Step 10: Reanalysis check
        prior_test = request.get("prior_genetic_test") or {}
        reanalysis = self.reanalysis.check_reanalysis(
            differential=differential,
            prior_test_date=prior_test.get("date"),
            prior_test_type=prior_test.get("type"),
        )

        # Step 11: WWCMM
        wwcmm = self.wwcmm.generate(differential, observed, phenotype_probs)

        # Step 12: Diagnostic entropy
        priors = np.array(list(dr_probs.values()))
        priors = priors / (priors.sum() or 1.0)
        current_entropy = -np.sum(priors * np.log2(priors + 1e-10))
        max_entropy = np.log2(max(len(priors), 2))

        # Assemble response
        return {
            "patient_id": request.get("patient_id", "unknown"),
            "deeprare_differential": differential,
            "deeprare_reasoning": deeprare_reasoning or None,
            "vae_disease_posteriors": {
                self.phenotype_resolver.idx_to_disease.get(i, f"disease_{i}"): float(p)
                for i, p in enumerate(disease_probs)
                if p > 0.01
            },
            "prediction_set": prediction_set,
            "diagnostic_entropy": {
                "current_bits": float(current_entropy),
                "max_bits": float(max_entropy),
                "confidence_sufficient": current_entropy < 1.0,
            },
            "next_best_steps": [
                {
                    "rank": i + 1,
                    "hpo_id": item.get("hpo_id", ""),
                    "hpo_name": self.phenotype_resolver.get_name(item.get("hpo_id", "")),
                    "ig_combined": item.get("ig_combined", 0),
                    "ig_vae": item.get("ig_vae_raw", 0),
                    "ig_bayesian": item.get("ig_bayesian_raw", 0),
                    "action_type": item.get("action", {}).get("action_type", ""),
                    "action_detail": item.get("action", {}).get("detail", ""),
                    "cost_tier": item.get("action", {}).get("cost_tier", 0),
                    "cost_efficiency": item.get("cost_efficiency", 0),
                    "equity_adjusted_score": item.get("equity_adjusted_score", 0),
                    "equity_steering_active": item.get("equity_steering_active", False),
                    "equity_category_boost": item.get("equity_category_boost", False),
                }
                for i, item in enumerate(ig_rankings[:10])
            ],
            "what_would_change_my_mind": wwcmm,
            "equity_audit": equity_result,
            "reanalysis": reanalysis,
            "model_metadata": {
                "gnn": "SHEPHERD-based GraphSAGE (fine-tuned)",
                "vae": f"EDDI-inspired Partial VAE (latent_dim={self.config.model.vae_latent_dim})",
                "conformal": (
                    f"Group-conditional RAPS "
                    f"(coverage={1 - self.conformal.alpha:.0%}, "
                    f"{self.conformal.n_groups} groups)"
                ),
                "ig_blend": (
                    f"alpha={self.dual_ig.alpha:.1f} (VAE) + "
                    f"{1 - self.dual_ig.alpha:.1f} (Bayesian)"
                ),
                "equity": (
                    "VAE reconstruction entropy + Mondrian conformal + acquisition steering"
                ),
            },
        }

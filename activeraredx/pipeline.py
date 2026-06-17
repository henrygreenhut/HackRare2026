"""
Main Orchestration Pipeline.

Loads all models and modules, runs the full ActiveRareDx analysis.
"""

import copy
import json
import logging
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

log = logging.getLogger(__name__)


def _load_temperature_from_checkpoint(ckpt_path: Path) -> float:
    """Load persisted temperature scaling factor, defaulting to 1.0."""
    temp_path = ckpt_path / "temperature_scaling.json"
    if not temp_path.exists():
        return 1.0
    try:
        with open(temp_path) as f:
            payload = json.load(f)
        temperature = float(payload.get("temperature", 1.0))
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"Invalid temperature value: {temperature}")
        return temperature
    except Exception as e:
        log.warning(
            "Failed to load temperature scaling from %s (%s); using 1.0",
            temp_path, e,
        )
        return 1.0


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
        self.vae_temperature = 1.0

        data_path = Path(data_dir)
        ckpt_path = Path(checkpoint_dir)
        self.vae_temperature = _load_temperature_from_checkpoint(ckpt_path)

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
        gnn_embed_dim = self.config.model.gnn_out_channels

        if pheno_emb_path.exists():
            self.phenotype_embeddings = torch.load(
                str(pheno_emb_path), map_location=self.device, weights_only=True
            )
            gnn_embed_dim = self.phenotype_embeddings.shape[1]
        else:
            n_p = max(self.phenotype_resolver.n_phenotypes, 100)
            self.phenotype_embeddings = torch.randn(
                n_p, gnn_embed_dim
            ).to(self.device)

        if disease_emb_path.exists():
            self.disease_embeddings = torch.load(
                str(disease_emb_path), map_location=self.device, weights_only=True
            )
        else:
            n_d = max(self.phenotype_resolver.n_diseases, 100)
            self.disease_embeddings = torch.randn(
                n_d, gnn_embed_dim
            ).to(self.device)

        self._gnn_embed_dim = gnn_embed_dim

        # Load Partial VAE — infer n_phenotypes/n_diseases from checkpoint
        # if available, to handle HPOA version drift
        vae_path = ckpt_path / "vae_best.pt"
        vae_n_phenotypes = self.phenotype_resolver.n_phenotypes
        vae_n_diseases = self.phenotype_resolver.n_diseases
        if vae_path.exists():
            vae_state = torch.load(
                str(vae_path), map_location=self.device, weights_only=True
            )
            # phenotype_decoder final layer: [n_phenotypes, hidden]
            if "phenotype_decoder.6.bias" in vae_state:
                vae_n_phenotypes = vae_state["phenotype_decoder.6.bias"].shape[0]
            # disease_decoder final layer: [n_diseases, hidden]
            if "disease_decoder.3.bias" in vae_state:
                vae_n_diseases = vae_state["disease_decoder.3.bias"].shape[0]

        self.vae = PartialVAE(
            n_phenotypes=vae_n_phenotypes,
            n_diseases=vae_n_diseases,
            gnn_embed_dim=gnn_embed_dim,
            latent_dim=self.config.model.vae_latent_dim,
            encoder_hidden=self.config.model.vae_encoder_hidden,
            decoder_hidden=self.config.model.vae_decoder_hidden,
        )

        if vae_path.exists():
            self.vae.load_state_dict(vae_state)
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
            eq_empirical = eq_params.get("empirical_coverage_by_group", {})
            eq_gap = eq_params.get("calibration_gap_by_group", {})
            self.conformal.group_thresholds = eq_params.get("group_thresholds", {})
            self.conformal.group_sizes = eq_params.get("group_sizes", {})
            self.conformal.group_boundaries = eq_params.get("group_boundaries", [0.3, 0.6])
            self.conformal.global_threshold = eq_params.get("global_threshold", 0.9)
            self.conformal.target_coverage = eq_params.get(
                "target_coverage", 1 - self.conformal.alpha
            )
            self.conformal.empirical_coverage_by_group = {
                int(k): float(v) for k, v in eq_empirical.items()
            }
            self.conformal.calibration_gap_by_group = {
                int(k): float(v) for k, v in eq_gap.items()
            }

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
                self.conformal.empirical_coverage_by_group[g] = 0.0
                self.conformal.calibration_gap_by_group[g] = 0.0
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

        # DeepRare interface — uses live sidecar when DEEPRARE_URL is set,
        # auto-selects GNN cosine mock if embeddings exist
        deeprare_url = os.environ.get("DEEPRARE_URL")
        self.deeprare = DeepRareInterface(
            mock_path=str(data_path / "rarebench"),
            hpoa_path=hpoa_path,
            live_url=deeprare_url,
            resolver=self.phenotype_resolver,
            checkpoint_dir=checkpoint_dir,
        )

    @property
    def models_loaded(self) -> bool:
        return self._models_loaded

    @staticmethod
    def fuse_disease_scores(
        vae_probs: np.ndarray,
        deeprare_posteriors: dict,
        disease_to_idx: dict,
        lambda_blend: float = 0.5,
    ) -> np.ndarray:
        """
        Log-linear fusion of DeepRare prior and VAE posterior.

        P_fused(d) proportional to P_vae(d)^lambda * P_dr(d)^(1-lambda)

        Handles dimension mismatch: DeepRare only scores top-k diseases while
        the VAE scores all diseases. Unscored diseases get a small floor prior
        from the DeepRare side.
        """
        n_diseases = len(vae_probs)
        dr_full = np.full(n_diseases, 1e-12)

        for disease_id, prob in deeprare_posteriors.items():
            idx = disease_to_idx.get(disease_id)
            if idx is not None and idx < n_diseases:
                dr_full[idx] = max(prob, 1e-12)

        log_fused = (
            lambda_blend * np.log(vae_probs + 1e-12)
            + (1 - lambda_blend) * np.log(dr_full)
        )
        log_fused -= log_fused.max()
        fused = np.exp(log_fused)
        return fused / fused.sum()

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
            fallback_dim = int(
                getattr(
                    self,
                    "_gnn_embed_dim",
                    getattr(self.config.model, "gnn_out_channels", self.phenotype_embeddings.shape[1]),
                )
            )
            obs_embeddings = torch.randn(
                1, 1, fallback_dim
            ).to(self.device)
            obs_indices = [0]

        obs_values = torch.ones(1, len(obs_indices), 1).to(self.device)
        obs_mask = torch.ones(1, len(obs_indices)).to(self.device)

        with torch.no_grad():
            vae_outputs = self.vae(obs_embeddings, obs_values, obs_mask)
            disease_logits = vae_outputs["disease_logits"] / max(
                float(getattr(self, "vae_temperature", 1.0)), 1e-6
            )
            disease_probs = F.softmax(disease_logits, dim=-1).squeeze(0).cpu().numpy()
            phenotype_probs = vae_outputs["phenotype_recon"].squeeze(0).cpu()

        # Step 4: Fuse DeepRare + VAE disease posteriors (log-linear)
        deeprare_posteriors = {d["disease_id"]: d.get("confidence", 0) for d in differential}
        dr_sum = sum(deeprare_posteriors.values()) or 1.0
        dr_probs = {k: v / dr_sum for k, v in deeprare_posteriors.items()}

        fused_probs = self.fuse_disease_scores(
            vae_probs=disease_probs,
            deeprare_posteriors=dr_probs,
            disease_to_idx=self.phenotype_resolver.disease_to_idx,
            lambda_blend=self.config.model.lambda_blend,
        )
        fused_posteriors = {
            self.phenotype_resolver.idx_to_disease.get(i, f"disease_{i}"): float(p)
            for i, p in enumerate(fused_probs)
        }

        # Step 5: Dual information gain
        ig_rankings = self.dual_ig.rank_acquisitions(
            observed_phenotypes=observed,
            disease_posteriors=fused_posteriors,
            phenotype_gnn_embeddings=obs_embeddings,
            phenotype_values=obs_values,
            mask=obs_mask,
            all_phenotype_embeddings=self.phenotype_embeddings,
            phenotype_likelihoods=profiles["phenotype_disease_matrix"],
            observed_indices=set(obs_indices),
            idx_to_phenotype=self.phenotype_resolver.idx_to_phenotype,
            phenotype_to_idx=self.phenotype_resolver.phenotype_to_idx,
            top_k=20,
            negated_phenotypes=set(negated),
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
        n_observed = len(observed)
        prediction_set = self.conformal.predict_set(fused_probs, n_observed)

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
            n_observed=n_observed,
        )

        steering_summary = EquityAwareAcquisitionSteerer.summarize_steering(
            ig_rankings, reconstruction_entropy, n_observed=n_observed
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

        # Step 12: Diagnostic entropy (computed on fused distribution)
        fused_nonzero = fused_probs[fused_probs > 1e-12]
        current_entropy = -float(np.sum(fused_nonzero * np.log2(fused_nonzero)))
        max_entropy = np.log2(max(len(fused_probs), 2))

        # Build fused differential (top diseases from fused distribution)
        fused_top_indices = np.argsort(-fused_probs)[:20]
        fused_differential = [
            {
                "disease_id": self.phenotype_resolver.idx_to_disease.get(int(i), f"disease_{i}"),
                "confidence": float(fused_probs[i]),
                "rank": rank + 1,
            }
            for rank, i in enumerate(fused_top_indices)
            if fused_probs[i] > 0.001
        ]

        # Assemble response
        next_best_steps = [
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
        ]

        next_recommended_protocol = None
        if next_best_steps:
            top_step = next_best_steps[0]
            next_recommended_protocol = {
                "protocol_name": top_step.get("action_type", ""),
                "recommendation_type": top_step.get("action_type", ""),
                "recommendation_detail": top_step.get("action_detail", ""),
                "recommended_hpo_id": top_step.get("hpo_id", ""),
                "recommended_hpo_name": top_step.get("hpo_name", ""),
                "expected_information_gain": float(top_step.get("ig_combined", 0.0)),
                "estimated_cost_tier": int(top_step.get("cost_tier", 0)),
                "estimated_cost_efficiency": float(top_step.get("cost_efficiency", 0.0)),
                "rationale": (
                    f"Prioritized for highest equity-adjusted information gain "
                    f"({top_step.get('ig_combined', 0.0):.4f}) at cost tier "
                    f"{top_step.get('cost_tier', 0)}."
                ),
            }

        return {
            "patient_id": request.get("patient_id", "unknown"),
            "deeprare_differential": differential,
            "deeprare_reasoning": deeprare_reasoning or None,
            "fused_differential": fused_differential,
            "vae_disease_posteriors": {
                self.phenotype_resolver.idx_to_disease.get(i, f"disease_{i}"): float(p)
                for i, p in enumerate(disease_probs)
                if p > 0.01
            },
            "fusion_metadata": {
                "lambda_blend": self.config.model.lambda_blend,
                "n_deeprare_diseases": len(dr_probs),
                "n_vae_diseases": int((disease_probs > 0.01).sum()),
            },
            "prediction_set": prediction_set,
            "diagnostic_entropy": {
                "current_bits": float(current_entropy),
                "max_bits": float(max_entropy),
                "confidence_sufficient": current_entropy < 1.0,
            },
            "next_best_steps": next_best_steps,
            "next_recommended_protocol": next_recommended_protocol,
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
                "deeprare_mock_type": getattr(self.deeprare, "mock_type", "unknown"),
            },
        }

    async def step(
        self,
        current_request: dict,
        new_phenotype_hpo_id: str,
        new_phenotype_present: bool = True,
    ) -> dict:
        """
        Closed-loop update: add a newly observed phenotype and re-analyze.

        Called after a clinician completes the recommended test. Updates the
        patient record and re-runs the full pipeline, returning an updated
        differential, IG ranking, and equity audit.
        """
        updated = copy.deepcopy(current_request)

        if new_phenotype_present:
            if new_phenotype_hpo_id not in updated["observed_phenotypes"]:
                updated["observed_phenotypes"].append(new_phenotype_hpo_id)
        else:
            negated = updated.setdefault("negated_phenotypes", [])
            if new_phenotype_hpo_id not in negated:
                negated.append(new_phenotype_hpo_id)
            updated.setdefault("absent_phenotypes", [])
            if new_phenotype_hpo_id not in updated["absent_phenotypes"]:
                updated["absent_phenotypes"].append(new_phenotype_hpo_id)

        # Clear any cached differential so DeepRare re-ranks with new evidence
        updated.pop("deeprare_differential", None)

        result = await self.analyze(updated)
        result["step_metadata"] = {
            "new_phenotype": new_phenotype_hpo_id,
            "phenotype_present": new_phenotype_present,
            "total_observed": len(updated["observed_phenotypes"]),
            "total_negated": len(updated.get("negated_phenotypes", [])),
        }
        return result

    async def simulate_acquisition_trajectory(
        self,
        patient: dict,
        n_steps: int = 5,
    ) -> list:
        """
        Greedy simulation: repeatedly take the top IG recommendation.

        Used to generate the "steps to diagnosis" evaluation metric.
        Records trajectory of step number, top disease, set size, RE,
        and cost tier at each step.
        """
        trajectory = []
        current = copy.deepcopy(patient)

        for step_num in range(n_steps):
            result = await self.analyze(current)

            next_steps = result.get("next_best_steps", [])
            trajectory.append({
                "step": step_num,
                "top_disease": (
                    result["deeprare_differential"][0]["disease_id"]
                    if result.get("deeprare_differential")
                    else None
                ),
                "prediction_set_size": result["prediction_set"]["set_size"],
                "reconstruction_entropy": result["equity_audit"]["reconstruction_entropy"],
                "top_recommendation": next_steps[0] if next_steps else None,
                "n_observed": len(current["observed_phenotypes"]),
            })

            if result["prediction_set"]["set_size"] == 1:
                break

            if not next_steps:
                break

            top_hpo = next_steps[0]["hpo_id"]
            if top_hpo not in current["observed_phenotypes"]:
                current["observed_phenotypes"].append(top_hpo)
            current.pop("deeprare_differential", None)

        return trajectory

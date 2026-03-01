# ActiveRareDx Model Architecture and Forward-Pass Spec

This document is a code-aligned architecture reference for AI agents working in this repository.  
It describes training and inference graphs, tensor/data contracts, forward-pass stages, artifacts, and module invariants.

## 1) Scope and Primary Entrypoints

Code paths covered:

- `training/train_all.py` (phase orchestrator)
- `training/train_gnn.py` (GNN training)
- `training/train_vae.py` (VAE training)
- `training/calibrate_conformal.py` (phase-4 conformal calibration)
- `training/synthetic_patients.py` and `training/dataset.py` (data generation and batching)
- `activeraredx/models/gnn_encoder.py` (SHEPHERD-compatible GNN)
- `activeraredx/models/partial_vae.py` (Partial VAE + IG + temperature wrapper)
- `activeraredx/models/bayesian_ig.py` and `activeraredx/models/dual_ig_engine.py` (acquisition ranking)
- `activeraredx/models/equitable_conformal.py` (group-conditional RAPS)
- `activeraredx/modules/equity_engine.py`, `equity_steering.py`, `action_mapper.py`
- `activeraredx/modules/phenotype_resolver.py`, `change_mind.py`, `reanalysis.py`
- `activeraredx/integrations/deeprare_interface.py`
- `activeraredx/pipeline.py` (production inference orchestration)

Primary runtime entrypoints:

- Training: `python training/train_all.py --phase <...>`
- Inference orchestration: `ActiveRareDxPipeline.analyze(request)`

## 2) System-Level Architecture

ActiveRareDx has two connected stacks:

1. Offline training/eval stack
2. Online inference/orchestration stack

### 2.1 Offline stack

1. Build KG from HPO/HPOA/gene files.
2. Train or extract GNN embeddings for phenotype/disease nodes.
3. Train Partial VAE on synthetic patient cases built from HPOA frequencies.
4. Evaluate and calibrate:
   - Fit temperature scaling on disease logits.
   - Audit calibration metrics (ECE, Recall@k).
   - Calibrate group-conditional conformal thresholds.
5. Persist artifacts used by inference.

### 2.2 Online stack

1. Obtain disease differential (DeepRare live or mock fallback).
2. Resolve disease phenotype profiles and matrices.
3. Encode observed phenotype set with Partial VAE.
4. Produce disease posterior and phenotype reconstruction probabilities.
5. Fuse DeepRare and VAE disease distributions.
6. Rank next acquisitions via dual IG (VAE + Bayesian).
7. Map to actions and cost-efficiency.
8. Compute reconstruction entropy and equity uncertainty decomposition.
9. Produce group-conditional conformal prediction set.
10. Apply equity-aware steering to acquisition ranking.
11. Produce WWCMM and reanalysis recommendations.
12. Return full API payload.

## 3) Artifact Contracts

Artifacts are expected in `checkpoints/` by default.

- `phenotype_embeddings.pt`: `torch.Tensor` shape `(N_phenotypes, D_gnn)`
- `disease_embeddings.pt`: `torch.Tensor` shape `(N_diseases, D_gnn)`
- `kg_metadata.pt`: dict with:
  - `phenotype_to_idx: Dict[str, int]`
  - `disease_to_idx: Dict[str, int]`
  - `disease_pheno_map: Dict[str, Dict[str, float]]`
  - `gnn_out_dim: int`
- `vae_best.pt`: `PartialVAE.state_dict()`
- `temperature_scaling.json`: dict:
  - `temperature`, `n_cases`, `nll_before`, `nll_after`, `ece_before`, `ece_after`, `fit_timestamp`
- `calibration_audit.json`: dict:
  - `ece` (post-temperature), `ece_pre_temperature`, `recall_at_1`, `recall_at_5`, `n_cases`, `warning`, `abort`, `temperature`
- `conformal_params.pkl`: dict:
  - `equitable`: per-group thresholds/sizes/coverage/gaps/boundaries/global threshold
  - `standard`: global threshold/alpha

## 4) Training Architecture and Data Flow

## 4.1 Phase Orchestrator (`training/train_all.py`)

Phases:

- `gnn`: build KG + fine-tune GNN + save embeddings and metadata
- `gnn-frozen`: load SHEPHERD-like dims, forward-only embedding extraction, save embeddings/metadata
- `vae-diagnostic`: 5-epoch short VAE run for sanity checking
- `vae`: full VAE training with early stopping
- `evaluate`: temperature fit -> audit -> conformal calibration
- `all`: `gnn -> vae -> evaluate`

### 4.1.1 Phase-4 ordering invariant

Current expected order in `phase_evaluate`:

1. Build calibration cases.
2. Collect raw disease logits and labels.
3. Fit temperature scaling.
4. Use temperature-scaled view for subsequent eval computations.
5. Run audit on scaled logits (`ece` is post-temperature).
6. Run conformal calibration using scaled logits via wrapped VAE.

## 4.2 Synthetic Patient Generation (`training/synthetic_patients.py`)

Per generated case:

- Input: `disease_phenotype_map[disease_id] = {hpo_id: frequency}`
- Sample `true_phenotypes` with Bernoulli draws by frequency.
- Mask random subset (30-70% default) into:
  - `observed_phenotypes`
  - `masked_phenotypes`
- Output case schema:
  - `disease_id: str`
  - `true_phenotypes: List[str]`
  - `observed_phenotypes: List[str]`
  - `masked_phenotypes: List[str]`

## 4.3 VAE Dataset/Batch (`training/dataset.py`)

### 4.3.1 `PatientDataset.__getitem__` output

- `phenotype_embeddings`: `(n_obs, D_gnn)`
- `phenotype_values`: `(n_obs, 1)` all ones
- `true_vector`: `(N_phenotypes,)` binary target over full phenotype space
- `disease_index`: scalar disease class index
- `n_observed`: scalar length

### 4.3.2 `patient_collate_fn` output

- `phenotype_embeddings`: `(B, max_n_obs, D_gnn)` padded with zeros
- `phenotype_values`: `(B, max_n_obs, 1)` padded zeros after real items
- `mask`: `(B, max_n_obs)` where 1 means real observation
- `true_vector`: `(B, N_phenotypes)`
- `disease_index`: `(B,)`

## 4.4 GNN Training (`training/train_gnn.py`)

Model: `KnowledgeGraphGNN`.

Per epoch:

1. Run single full-graph forward: `all_embeddings = model(edge_index)`.
2. Slice phenotype and disease node embeddings via `node_type_ranges`.
3. For each synthetic patient:
   - build patient embedding by pooling observed phenotype node embeddings (`encode_patient`)
   - sample negative disease
   - accumulate triplets `(anchor=patient, positive=true disease, negative=random disease)`
4. Compute triplet margin loss in chunks, single backward/step.
5. Gradient clipping and optional AMP scaler update.

Optimization target:

- Encourage patient embedding to be closer to true disease embedding than random disease embeddings.

## 4.5 VAE Training (`training/train_vae.py`)

Per batch:

1. Forward through `PartialVAE`.
2. Compute combined loss:
   - reconstruction BCE over full phenotype vector
   - KL divergence
   - disease cross-entropy over disease logits
3. Backprop, gradient clipping, optimizer step.

Validation:

- Same forward/loss path without gradients.
- Track disease accuracy from `argmax(disease_logits)`.
- Early stopping on validation loss, best checkpoint in `vae_best.pt`.

## 4.6 Evaluation and Calibration

### 4.6.1 Logit collection

`collect_calibration_logits_labels(...)`:

- Iterates calibration cases.
- Encodes observed phenotypes as `(1, n_obs, D_gnn)` + values/mask.
- Runs VAE forward.
- Stores disease logits `(N_diseases,)` and true disease indices.

Returns:

- `logits`: `(N_cases, N_diseases)`
- `labels`: `(N_cases,)`

### 4.6.2 Calibration metrics

`_compute_calibration_metrics(logits, labels)` returns:

- `ece`, `recall_at_1`, `recall_at_5`, `n_cases`, `warning`, `abort`

Note: `warning` and `abort` are forced to Python bool for JSON safety.

### 4.6.3 Temperature fitting

`fit_temperature_scaling(...)`:

- Learns scalar `T > 0` by minimizing cross-entropy on `logits / T` via LBFGS.
- Persists before/after NLL and ECE.

### 4.6.4 Conformal calibration

`calibrate_conformal(...)`:

1. Runs (possibly temperature-scaled) VAE on calibration cases.
2. Computes reconstruction entropy per case.
3. Calibrates:
   - equitable group-conditional thresholds
   - standard single-threshold baseline
4. Saves `conformal_params.pkl`.

## 5) Core Model Specs

## 5.1 KnowledgeGraphGNN (`activeraredx/models/gnn_encoder.py`)

Architecture:

- Node embedding table: `nn.Embedding(num_nodes, nfeat)`
- Stacked `GATv2Conv` layers:
  - default 3 layers
  - normalization: `LayerNorm` + `BatchNorm` on intermediate layers
  - `LeakyReLU` + dropout on intermediate layers
- Optional gradient checkpointing during training.

Forward:

- Input:
  - `edge_index`: `(2, E)`
  - optional `n_ids`: node ids; else all node ids
- Output:
  - `all_embeddings`: `(num_nodes, output * n_heads)`

Helper contracts:

- `get_typed_embeddings(all_embeddings, node_type_ranges)` returns per-node-type slices.
- `encode_patient(phenotype_embeddings, observed_indices, pooling)` returns `(D_gnn,)`.

## 5.2 PartialVAE (`activeraredx/models/partial_vae.py`)

## 5.2.1 Encoder path

- Input tensors:
  - `phenotype_gnn_embeddings`: `(B, N_obs, D_gnn)`
  - `phenotype_values`: `(B, N_obs, 1)` binary observed values
  - `mask`: `(B, N_obs)` float/bool; 1 means valid observation
- PointNet-style set encoding:
  - concat: `(B, N_obs, D_gnn + 1)`
  - per-element MLP
  - mask + masked max pooling over `N_obs`
  - pooled set representation: `(B, H_enc)`
- Latent parameters:
  - `mu = fc_mu(h)`: `(B, D_z)`
  - `logvar = fc_logvar(h)`: `(B, D_z)`

## 5.2.2 Reparameterization

- `std = exp(0.5 * logvar)`
- `eps ~ N(0, I)` with same shape
- `z = mu + eps * std`: `(B, D_z)`

## 5.2.3 Decoder heads

- Phenotype head (`phenotype_decoder` + Sigmoid):
  - input `z`: `(B, D_z)`
  - output `phenotype_recon`: `(B, N_phenotypes)` probabilities in `(0,1)`
- Disease head (`disease_decoder`):
  - input `z`: `(B, D_z)`
  - output `disease_logits`: `(B, N_diseases)` unnormalized logits

## 5.2.4 `forward(...)` return contract

Returns dict:

- `mu`: `(B, D_z)`
- `logvar`: `(B, D_z)`
- `z`: `(B, D_z)`
- `phenotype_recon`: `(B, N_phenotypes)`
- `disease_logits`: `(B, N_diseases)`

## 5.2.5 `compute_loss(...)` contract

Inputs:

- `outputs` from forward
- `true_phenotype_vector`: `(B, N_phenotypes)`
- `true_disease_index`: `(B,)`

Loss:

- `recon_loss = BCE(phenotype_recon, true_phenotype_vector)`
- `kl_loss = KL(q(z|x_obs) || N(0,I))`
- `disease_loss = CE(disease_logits, true_disease_index)`
- `total = recon + beta*kl + disease_weight*disease_loss`

Returns dict:

- `total` (tensor for backward)
- `recon`, `kl`, `disease_ce` (scalars)

## 5.2.6 VAE Information Gain path

`compute_information_gain(...)` inputs:

- current observed set tensors
- `candidate_phenotype_embedding`: `(1,1,D_gnn)`
- `candidate_phenotype_index: Optional[int]`
- `n_mc_samples` default 10

Internal forward states:

1. Current posterior params: `mu_0, logvar_0 = encode(x_obs)`.
2. Hypothetical positive update:
   - append candidate embedding and value `1`
   - encode -> `mu_pos, logvar_pos`
3. Hypothetical negative update:
   - append candidate embedding and value `0`
   - encode -> `mu_neg, logvar_neg`
4. Estimate `p_positive`:
   - if candidate index provided:
     - sample `K` latent draws from `q(z|x_obs)`
     - decode phenotype probabilities
     - average candidate phenotype probability across samples
     - clamp to `[1e-6, 1-1e-6]`
   - else fallback `p_positive=0.5`
5. Compute:
   - `kl_if_positive = KL(q_pos || q_current)`
   - `kl_if_negative = KL(q_neg || q_current)`
   - `information_gain = p_pos * KL_pos + (1-p_pos) * KL_neg`

Returns dict:

- `information_gain`
- `p_positive`, `p_negative`
- `kl_if_positive`, `kl_if_negative`

`compute_all_information_gains(...)` loops all unobserved phenotype indices and passes `candidate_phenotype_index=j`.

## 5.3 TemperatureScaledVAE wrapper

`TemperatureScaledVAE(vae, temperature)`:

- delegates underlying VAE forward
- transforms only disease logits:
  - `disease_logits = disease_logits / temperature`
- phenotype path is unchanged

This is used in phase-4 and inference to keep calibration consistent.

## 6) Inference Forward Pass (`ActiveRareDxPipeline.analyze`)

Input request schema:

- `patient_id: str`
- `observed_phenotypes: List[str]`
- `negated_phenotypes: List[str]` optional
- `deeprare_differential: List[dict]` optional
- `prior_genetic_test: dict` optional
- `settings: dict` optional

### 6.1 Startup-loaded components (constructor)

- Phenotype resolver (disease profiles + mappings).
- GNN embeddings from checkpoints (or random fallback).
- `PartialVAE` weights from `vae_best.pt` if present.
- Temperature from `temperature_scaling.json` (fallback `1.0`).
- Conformal thresholds from `conformal_params.pkl` if present.
- Modules: dual IG, action mapper, reconstruction entropy, equity steering, WWCMM, reanalysis, DeepRare interface.

### 6.2 Step-by-step runtime graph

1. Differential source
   - If `request["deeprare_differential"]` exists, use it.
   - Else call `DeepRareInterface.diagnose(observed)`.
   - Output: `differential: List[{disease_id, confidence, ...}]`.

2. Phenotype profile resolution
   - `profiles = phenotype_resolver.resolve(differential, observed_set, negated_set)`.
   - Output includes `disease_profiles` and `phenotype_disease_matrix`.

3. Build VAE observed tensors
   - map observed HPOs to indices (`obs_indices`).
   - `obs_embeddings`: `(1, n_obs, D_gnn)`
   - `obs_values`: `(1, n_obs, 1)` all ones
   - `obs_mask`: `(1, n_obs)` ones
   - If empty observed set: fallback random `(1,1,D_gnn)` with `obs_indices=[0]`.

4. VAE forward
   - `vae_outputs = vae(obs_embeddings, obs_values, obs_mask)`.
   - `disease_logits_scaled = vae_outputs["disease_logits"] / temperature`.
   - `disease_probs = softmax(disease_logits_scaled)` -> `(N_diseases,)` numpy.
   - `phenotype_probs = vae_outputs["phenotype_recon"]` -> `(N_phenotypes,)` tensor.

5. DeepRare + VAE fusion
   - Build full DeepRare prior vector with floor `1e-12` for unscored diseases.
   - Compute log-linear fusion:
     - `log_fused = lambda*log(P_vae) + (1-lambda)*log(P_deeprare)`
     - exponentiate and normalize.
   - Output: `fused_probs` and `fused_posteriors`.

6. Dual information gain ranking
   - Call `DualInformationGainEngine.rank_acquisitions(...)`.
   - Inputs include:
     - current observed HPO ids
     - `fused_posteriors`
     - VAE tensors (`obs_embeddings`, `obs_values`, `obs_mask`)
     - full phenotype embedding matrix
     - `profiles["phenotype_disease_matrix"]`
     - mappings and observed index set
   - Output: ranked acquisition candidates with IG components.

7. Action mapping and cost-efficiency
   - For each IG candidate, map HPO to action and cost tier.
   - Compute `cost_efficiency`.
   - Sort by cost efficiency descending.

8. Reconstruction entropy
   - `re_result = ReconstructionEntropyComputer.compute(...)`.
   - Output includes total RE, epistemic, aleatoric, per-phenotype arrays, group label.

9. Group-conditional conformal prediction set
   - `prediction_set = conformal.predict_set(fused_probs, reconstruction_entropy)`.
   - Output includes set indices, set size, group metadata, coverage metadata.

10. Equity-aware acquisition steering
    - Build observed categories and expected categories from profiles.
    - `ig_rankings = equity_steerer.steer(...)`.
    - Output ranking includes equity-adjusted fields.

11. Reanalysis trigger
    - `reanalysis = reanalysis_module.check_reanalysis(...)`.

12. WWCMM generation
    - `wwcmm = WhatWouldChangeMindGenerator.generate(differential, observed, phenotype_probs)`.

13. Diagnostic entropy + payload assembly
    - Computes entropy of fused distribution.
    - Builds top fused differential, next-best steps, recommended protocol, equity audit, metadata.

### 6.3 Response structure (top-level)

Main keys returned by `analyze`:

- `patient_id`
- `deeprare_differential`
- `deeprare_reasoning`
- `fused_differential`
- `vae_disease_posteriors`
- `fusion_metadata`
- `prediction_set`
- `diagnostic_entropy`
- `next_best_steps`
- `next_recommended_protocol`
- `what_would_change_my_mind`
- `equity_audit`
- `reanalysis`
- `model_metadata`

## 7) Acquisition Subsystem Details

## 7.1 Bayesian IG (`bayesian_ig.py`)

Given disease posterior and phenotype likelihoods:

- Computes candidate `p_positive` from posterior-weighted likelihoods.
- Computes posterior-if-positive and posterior-if-negative via Bayes update.
- Computes expected entropy reduction:
  - `IG = H_current - [p_pos*H_pos + p_neg*H_neg]`.

Ranks all unobserved phenotypes.

## 7.2 Dual IG blending (`dual_ig_engine.py`)

1. VAE IG and Bayesian IG are computed independently.
2. Each branch is max-normalized.
3. Combined score:
   - `ig_combined = alpha * ig_vae_norm + (1-alpha) * ig_bayes_norm`.
4. Top-k returned with both raw and normalized component scores.

## 8) Equity Subsystem Details

## 8.1 Reconstruction entropy (`equity_engine.py`)

Uses MC decoding (`n_mc_samples` default 50):

1. Encode current observations to `mu, logvar`.
2. Sample multiple `z` and decode phenotype probabilities.
3. Compute:
   - per-sample entropy -> aleatoric component
   - entropy of mean probabilities -> total predictive entropy
   - epistemic = total - aleatoric
4. Aggregate scalar outputs:
   - `reconstruction_entropy` (mean total entropy over phenotypes)
   - `epistemic_uncertainty`, `aleatoric_uncertainty`
5. Assign quality group:
   - HIGH if RE < 0.3
   - MEDIUM if 0.3 <= RE < 0.6
   - LOW if RE >= 0.6

## 8.2 Equitable conformal (`equitable_conformal.py`)

Calibration:

- Compute conformal scores from sorted disease score cumulative sums with RAPS regularization.
- Learn per-group thresholds (`q_hat_g`) by RE group.
- Fallback to global threshold for small groups (`MIN_GROUP_SIZE`).

Inference:

- Assign group by RE.
- Use group threshold to find smallest prediction set satisfying cumulative mass + reg >= threshold.
- Return set metadata and coverage diagnostics.

## 8.3 Equity-aware steering (`equity_steering.py`)

If RE below onset (`0.3`):

- ranking passes through, no steering flags.

If RE >= onset:

- increase cost sensitivity with RE intensity,
- boost candidates from missing body-system categories,
- add epistemic-based bonus,
- resort by `equity_adjusted_score`.

## 9) Auxiliary Inference Modules

## 9.1 Phenotype resolver

`PhenotypeProfileResolver`:

- loads HPOA disease->phenotype frequencies,
- builds phenotype/disease index maps,
- builds HPO category map via ontology ancestors,
- resolves differential into disease profiles and phenotype likelihood matrix.

## 9.2 DeepRare interface

`DeepRareInterface` selection order:

1. live sidecar API (if configured and healthy),
2. GNN cosine mock (if embeddings exist),
3. Jaccard mock fallback.

## 9.3 WWCMM generator

Generates supporting/contradicting/decisive phenotypes per disease using:

- disease profile frequencies,
- current observed phenotypes,
- VAE phenotype probabilities (if provided) for conditional reasoning.

## 9.4 Reanalysis trigger

Checks whether prior genetic test should be reanalyzed based on:

- new gene-disease association dates vs test date,
- elapsed time since test.

## 10) Closed-Loop APIs

Additional pipeline methods:

- `step(current_request, new_phenotype_hpo_id, new_phenotype_present=True)`
  - mutates observed/negated phenotypes and reruns `analyze`.
- `simulate_acquisition_trajectory(patient, n_steps=5)`
  - greedily applies top recommended phenotype each step and records trajectory metrics.

## 11) Critical Invariants for Future Changes

1. Keep phenotype index mapping consistent across:
   - KG metadata
   - embedding tensors
   - VAE decoder output indices
   - resolver mappings

2. Temperature and conformal artifacts must remain run-consistent:
   - same temperature used by audit and conformal calibration in a phase-4 run.

3. IG correctness:
   - expected IG must use weighted expectation by `p_positive`, not fixed `0.5`.
   - if available, `p_positive` should come from MC decode estimate under current posterior.

4. JSON artifacts should serialize pure Python primitives for robust persistence.

5. If conformal params are missing, inference runs with defaults but loses calibrated group guarantees.

## 12) Fast Navigation Map

- Inference orchestrator: `activeraredx/pipeline.py`
- VAE model and IG: `activeraredx/models/partial_vae.py`
- Dual IG: `activeraredx/models/dual_ig_engine.py`
- Bayesian IG: `activeraredx/models/bayesian_ig.py`
- Equity entropy: `activeraredx/modules/equity_engine.py`
- Conformal: `activeraredx/models/equitable_conformal.py`
- Equity steering: `activeraredx/modules/equity_steering.py`
- Action mapping: `activeraredx/modules/action_mapper.py`
- Training orchestration: `training/train_all.py`
- VAE trainer: `training/train_vae.py`
- GNN trainer: `training/train_gnn.py`
- Conformal calibration script: `training/calibrate_conformal.py`

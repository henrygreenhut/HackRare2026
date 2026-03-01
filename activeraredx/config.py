"""
Central configuration for ActiveRareDx.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    gnn_nfeat: int = 256
    gnn_hidden: int = 64
    gnn_output: int = 256
    gnn_n_heads: int = 2
    gnn_num_layers: int = 3
    gnn_dropout: float = 0.3
    gnn_out_channels: int = 512  # output * n_heads

    vae_latent_dim: int = 32
    vae_encoder_hidden: int = 128
    vae_decoder_hidden: int = 256
    vae_beta: float = 1.0
    vae_disease_weight: float = 5.0
    vae_temperature: float = 1.0  # post-hoc temperature scaling; >1 softens predictions

    ig_alpha: float = 0.6
    ig_n_mc_samples: int = 50

    conformal_alpha: float = 0.10
    conformal_n_groups: int = 3
    conformal_lambda_reg: float = 0.01
    conformal_k_reg: int = 5

    re_n_mc_samples: int = 50

    # Fusion: log-linear blend of DeepRare prior and VAE posterior
    # 0 = DeepRare only, 1 = VAE only
    lambda_blend: float = 0.5


@dataclass
class DataConfig:
    data_dir: str = "data/"
    checkpoint_dir: str = "checkpoints/"

    hpoa_path: str = "data/phenotype.hpoa"
    hpo_obo_path: str = "data/hp.obo"
    orphanet_product4_path: str = "data/en_product4.xml"
    orphanet_product1_path: str = "data/en_product1.xml"
    genemap_path: str = "data/genemap2.txt"
    gene_pheno_path: str = "data/genes_to_phenotypes.txt"
    rarebench_path: str = "data/rarebench/"
    shepherd_dir: str = "data/shepherd/"


@dataclass
class TrainingConfig:
    gnn_epochs: int = 50
    gnn_lr: float = 1e-4
    vae_epochs: int = 100
    vae_lr: float = 3e-4
    batch_size: int = 256
    max_patience: int = 10
    device: str = "cuda"

    n_patients_per_disease: int = 20
    mask_ratio_min: float = 0.3
    mask_ratio_max: float = 0.7
    min_phenotypes: int = 2
    max_phenotypes: int = 50
    seed: int = 42


@dataclass
class InferenceConfig:
    device: str = "cpu"
    confidence_level: float = 0.90
    cost_sensitivity: float = 0.3
    top_k_recommendations: int = 10
    top_k_ig: int = 20


@dataclass
class ActiveRareDxConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

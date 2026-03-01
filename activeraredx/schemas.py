"""
Pydantic request/response models for the ActiveRareDx API.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


class AnalysisRequest(BaseModel):
    patient_id: str = "unknown"
    observed_phenotypes: List[str] = Field(..., min_length=1)
    negated_phenotypes: List[str] = Field(default_factory=list)
    deeprare_differential: Optional[List[Dict[str, Any]]] = None
    prior_genetic_test: Optional[Dict[str, str]] = None
    settings: Optional[Dict[str, Any]] = None

    model_config = {"json_schema_extra": {
        "examples": [{
            "patient_id": "patient_001",
            "observed_phenotypes": ["HP:0001382", "HP:0000974", "HP:0001519"],
            "negated_phenotypes": [],
        }]
    }}


class DiseaseCandidate(BaseModel):
    disease_id: str
    disease_name: str = ""
    confidence: float
    matching_phenotypes: List[str] = Field(default_factory=list)
    reasoning: str = ""


class NextStep(BaseModel):
    rank: int
    hpo_id: str
    hpo_name: str = ""
    ig_combined: float
    ig_vae: float = 0.0
    ig_bayesian: float = 0.0
    action_type: str = ""
    action_detail: str = ""
    cost_tier: int = 0
    cost_efficiency: float = 0.0
    equity_adjusted_score: float = 0.0
    equity_steering_active: bool = False
    equity_category_boost: bool = False


class PredictionSet(BaseModel):
    prediction_set_indices: List[int]
    set_size: int
    coverage_guarantee: float
    target_coverage: float = 0.0
    empirical_coverage: float = 0.0
    calibration_gap: float = 0.0
    data_quality_group: str
    group_threshold: float
    global_threshold: float
    calibration_group_size: int
    note: str = ""


class DiagnosticEntropy(BaseModel):
    current_bits: float
    max_bits: float
    confidence_sufficient: bool


class EquityAudit(BaseModel):
    reconstruction_entropy: float
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    data_quality_score: float
    data_quality_group: str
    interpretation: str
    n_observed: int = 0
    n_categories_observed: int = 0
    n_categories_expected: int = 0
    missing_categories: List[str] = Field(default_factory=list)
    steering_summary: Dict[str, Any] = Field(default_factory=dict)
    conformal_coverage_report: Dict[str, Any] = Field(default_factory=dict)


class ReanalysisResult(BaseModel):
    reanalysis_recommended: bool
    reason: str
    new_associations: List[Dict[str, str]] = Field(default_factory=list)
    days_since_test: int = 0


class ModelMetadata(BaseModel):
    gnn: str = ""
    vae: str = ""
    conformal: str = ""
    ig_blend: str = ""
    equity: str = ""
    deeprare_mock_type: str = ""


class FusedDisease(BaseModel):
    disease_id: str
    confidence: float
    rank: int


class FusionMetadata(BaseModel):
    lambda_blend: float
    n_deeprare_diseases: int
    n_vae_diseases: int


class RecommendedProtocol(BaseModel):
    protocol_name: str = ""
    recommendation_type: str = ""
    recommendation_detail: str = ""
    recommended_hpo_id: str = ""
    recommended_hpo_name: str = ""
    expected_information_gain: float = 0.0
    estimated_cost_tier: int = 0
    estimated_cost_efficiency: float = 0.0
    rationale: str = ""


class AnalysisResponse(BaseModel):
    patient_id: str
    deeprare_differential: List[DiseaseCandidate]
    deeprare_reasoning: Optional[Dict[str, str]] = None
    fused_differential: List[FusedDisease] = Field(default_factory=list)
    vae_disease_posteriors: Dict[str, float] = Field(default_factory=dict)
    fusion_metadata: Optional[FusionMetadata] = None
    prediction_set: PredictionSet
    diagnostic_entropy: DiagnosticEntropy
    next_best_steps: List[NextStep]
    next_recommended_protocol: Optional[RecommendedProtocol] = None
    what_would_change_my_mind: Dict[str, Any] = Field(default_factory=dict)
    equity_audit: EquityAudit
    reanalysis: ReanalysisResult
    model_metadata: ModelMetadata = Field(default_factory=ModelMetadata)
    step_metadata: Optional[Dict[str, Any]] = None


class StepRequest(BaseModel):
    """Request for closed-loop phenotype acquisition step."""
    patient_id: str = "unknown"
    observed_phenotypes: List[str] = Field(..., min_length=1)
    negated_phenotypes: List[str] = Field(default_factory=list)
    new_phenotype_hpo_id: str = Field(..., description="HPO ID of the newly observed phenotype")
    new_phenotype_present: bool = Field(
        default=True,
        description="True if phenotype is present, False if absent",
    )
    prior_genetic_test: Optional[Dict[str, str]] = None
    settings: Optional[Dict[str, Any]] = None

    model_config = {"json_schema_extra": {
        "examples": [{
            "patient_id": "patient_001",
            "observed_phenotypes": ["HP:0001382", "HP:0000974"],
            "new_phenotype_hpo_id": "HP:0001519",
            "new_phenotype_present": True,
        }]
    }}


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "2.0.0"
    models_loaded: bool = False
    deeprare_available: bool = False

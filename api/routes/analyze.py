"""
Analysis endpoint — main patient analysis route.
"""

from fastapi import APIRouter, Depends, HTTPException
from activeraredx.schemas import AnalysisRequest, AnalysisResponse, StepRequest
from api.dependencies import get_pipeline

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_patient(
    request: AnalysisRequest,
    pipeline=Depends(get_pipeline),
):
    """
    Run full ActiveRareDx analysis on a patient case.

    Returns differential diagnosis, next-best-steps, prediction sets,
    equity audit, WWCMM report, and reanalysis recommendations.
    """
    try:
        result = await pipeline.analyze(request.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/step")
async def step_patient(
    request: StepRequest,
    pipeline=Depends(get_pipeline),
):
    """
    Closed-loop phenotype acquisition step.

    Accepts the current patient state plus a newly observed phenotype,
    re-runs the full pipeline, and returns an updated analysis.
    """
    try:
        patient_state = {
            "patient_id": request.patient_id,
            "observed_phenotypes": request.observed_phenotypes,
            "negated_phenotypes": request.negated_phenotypes,
        }
        if request.prior_genetic_test:
            patient_state["prior_genetic_test"] = request.prior_genetic_test

        result = await pipeline.step(
            current_request=patient_state,
            new_phenotype_hpo_id=request.new_phenotype_hpo_id,
            new_phenotype_present=request.new_phenotype_present,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze/quick")
async def analyze_quick(
    request: AnalysisRequest,
    pipeline=Depends(get_pipeline),
):
    """
    Quick analysis returning only top-3 next steps and prediction set.
    """
    try:
        result = await pipeline.analyze(request.model_dump())
        return {
            "patient_id": result["patient_id"],
            "next_best_steps": result["next_best_steps"][:3],
            "next_recommended_protocol": result.get("next_recommended_protocol"),
            "prediction_set": result["prediction_set"],
            "calibration_gap": result["prediction_set"].get("calibration_gap", 0.0),
            "data_quality_group": result["equity_audit"]["data_quality_group"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

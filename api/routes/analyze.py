"""
Analysis endpoint — main patient analysis route.
"""

from fastapi import APIRouter, Depends, HTTPException
from activeraredx.schemas import AnalysisRequest, AnalysisResponse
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
            "prediction_set": result["prediction_set"],
            "data_quality_group": result["equity_audit"]["data_quality_group"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

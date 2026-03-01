"""
DeepRare Sidecar — thin FastAPI wrapper around DeepRare's make_diagnosis().

This service imports DeepRare's actual code and exposes it over HTTP so
the ActiveRareDx API can call it without bundling Java 21 / ChromeDriver.
"""

import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Any, Dict

logger = logging.getLogger("deeprare_sidecar")

# Add the cloned DeepRare repo to the Python path
DEEPRARE_ROOT = Path(__file__).resolve().parent.parent / "DeepRare"
sys.path.insert(0, str(DEEPRARE_ROOT))


class DiagnoseRequest(BaseModel):
    hpo_terms: List[str] = Field(..., min_length=1)
    top_k: int = 5


class DiagnoseResponse(BaseModel):
    result: Dict[str, Any]
    status: str = "ok"


_deeprare_ready = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load DeepRare models/data on startup."""
    global _deeprare_ready
    try:
        # Import DeepRare's setup (their code may vary — adjust as needed)
        from diagnosis import make_diagnosis  # noqa: F401
        _deeprare_ready = True
        logger.info("DeepRare loaded successfully")
    except ImportError as e:
        logger.warning("DeepRare not importable (repo missing?): %s", e)
    yield


app = FastAPI(title="DeepRare Sidecar", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "deeprare_loaded": _deeprare_ready}


@app.post("/api/diagnose", response_model=DiagnoseResponse)
async def diagnose(req: DiagnoseRequest):
    if not _deeprare_ready:
        raise HTTPException(503, "DeepRare models not loaded")

    try:
        from diagnosis import make_diagnosis

        # Construct a patient dict in DeepRare's expected format
        patient = {
            "hpo_terms": req.hpo_terms,
            "patient_name": "sidecar_patient",
        }

        result = make_diagnosis(patient)
        return DiagnoseResponse(result=result, status="ok")

    except Exception as e:
        logger.exception("DeepRare diagnosis failed")
        raise HTTPException(500, f"Diagnosis failed: {e}")

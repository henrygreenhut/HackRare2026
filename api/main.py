"""
FastAPI application for ActiveRareDx.
"""

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from activeraredx.schemas import HealthResponse
from api.routes import analyze, phenotype, disease
from api.dependencies import get_pipeline

app = FastAPI(
    title="ActiveRareDx",
    description=(
        "GNN + Partial-VAE decision-support layer for rare disease diagnosis. "
        "Wraps around DeepRare to recommend the next best diagnostic step "
        "with equalized conformal coverage guarantees."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router)
app.include_router(phenotype.router)
app.include_router(disease.router)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    pipeline = get_pipeline()
    deeprare_live = await pipeline.deeprare.is_live_available()
    return HealthResponse(
        status="ok",
        version="2.0.0",
        models_loaded=pipeline.models_loaded,
        deeprare_available=deeprare_live,
    )


@app.get("/")
async def root():
    return {
        "name": "ActiveRareDx",
        "version": "2.0.0",
        "tagline": "DeepRare tells you what it could be. ActiveRareDx tells you what to do next.",
        "docs": "/docs",
    }

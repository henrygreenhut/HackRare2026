"""
Disease lookup endpoints.
"""

from fastapi import APIRouter, Depends
from api.dependencies import get_pipeline

router = APIRouter(prefix="/api/disease", tags=["disease"])


@router.get("/{disease_id}")
async def get_disease(
    disease_id: str,
    pipeline=Depends(get_pipeline),
):
    """Get phenotype profile for a disease."""
    profile = pipeline.phenotype_resolver.get_profile(disease_id)

    phenotypes = []
    for hpo_id, freq in sorted(profile.items(), key=lambda x: x[1], reverse=True):
        phenotypes.append({
            "hpo_id": hpo_id,
            "name": pipeline.phenotype_resolver.get_name(hpo_id),
            "frequency": freq,
        })

    return {
        "disease_id": disease_id,
        "n_phenotypes": len(phenotypes),
        "phenotypes": phenotypes,
    }


@router.get("/{disease_id}/genes")
async def get_disease_genes(
    disease_id: str,
    pipeline=Depends(get_pipeline),
):
    """Get genes associated with a disease (from OMIM)."""
    genes = []
    if hasattr(pipeline.reanalysis, "gene_disease_map"):
        for gene, diseases in pipeline.reanalysis.gene_disease_map.items():
            if any(disease_id in str(d) for d in diseases):
                genes.append(gene)

    return {"disease_id": disease_id, "genes": genes}

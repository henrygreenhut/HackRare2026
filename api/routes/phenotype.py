"""
Phenotype lookup endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException
from api.dependencies import get_pipeline

router = APIRouter(prefix="/api/phenotype", tags=["phenotype"])


@router.get("/search")
async def search_phenotypes(
    query: str,
    limit: int = 20,
    pipeline=Depends(get_pipeline),
):
    """Search HPO terms by name or ID."""
    results = []
    query_lower = query.lower()

    for hpo_id, name in pipeline.phenotype_resolver.hpo_names.items():
        if query_lower in name.lower() or query_lower in hpo_id.lower():
            results.append({"hpo_id": hpo_id, "name": name})
            if len(results) >= limit:
                break

    return {"results": results, "total": len(results)}


@router.get("/{hpo_id}")
async def get_phenotype(
    hpo_id: str,
    pipeline=Depends(get_pipeline),
):
    """Get details for a specific HPO term."""
    name = pipeline.phenotype_resolver.get_name(hpo_id)
    category = pipeline.phenotype_resolver.hpo_category_map.get(hpo_id)
    action = pipeline.action_mapper.map_phenotype_to_action(hpo_id)

    return {
        "hpo_id": hpo_id,
        "name": name,
        "category": category,
        "action": action,
    }


@router.get("/{hpo_id}/diseases")
async def get_phenotype_diseases(
    hpo_id: str,
    limit: int = 20,
    pipeline=Depends(get_pipeline),
):
    """Get diseases associated with a phenotype."""
    diseases = []
    for disease_id, profile in pipeline.phenotype_resolver.disease_phenotype_map.items():
        if hpo_id in profile:
            diseases.append({
                "disease_id": disease_id,
                "frequency": profile[hpo_id],
            })

    diseases.sort(key=lambda x: x["frequency"], reverse=True)
    return {"hpo_id": hpo_id, "diseases": diseases[:limit]}

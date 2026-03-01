"""
FastAPI dependency injection for the ActiveRareDx pipeline singleton.
"""

from functools import lru_cache
import os

from activeraredx.pipeline import ActiveRareDxPipeline
from activeraredx.config import ActiveRareDxConfig

_pipeline_instance = None


def get_pipeline() -> ActiveRareDxPipeline:
    """Get or create the pipeline singleton."""
    global _pipeline_instance
    if _pipeline_instance is None:
        config = ActiveRareDxConfig()
        _pipeline_instance = ActiveRareDxPipeline(
            config=config,
            checkpoint_dir=os.environ.get("CHECKPOINT_DIR", "checkpoints/"),
            data_dir=os.environ.get("DATA_DIR", "data/"),
            device=os.environ.get("DEVICE", "cpu"),
            confidence_level=float(os.environ.get("CONFIDENCE_LEVEL", "0.90")),
            cost_sensitivity=float(os.environ.get("COST_SENSITIVITY", "0.3")),
        )
    return _pipeline_instance

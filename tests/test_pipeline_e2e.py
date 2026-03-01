"""End-to-end pipeline tests (smoke tests without real data)."""

import pytest
import asyncio
from unittest.mock import patch, MagicMock


class TestPipelineSmoke:
    """Smoke tests that verify the pipeline can be imported and structured."""

    def test_import_pipeline(self):
        from activeraredx.pipeline import ActiveRareDxPipeline
        assert ActiveRareDxPipeline is not None

    def test_import_schemas(self):
        from activeraredx.schemas import AnalysisRequest, AnalysisResponse
        assert AnalysisRequest is not None
        assert AnalysisResponse is not None

    def test_schema_validation(self):
        from activeraredx.schemas import AnalysisRequest

        req = AnalysisRequest(
            patient_id="test_001",
            observed_phenotypes=["HP:0001382", "HP:0000974"],
        )
        assert req.patient_id == "test_001"
        assert len(req.observed_phenotypes) == 2

    def test_schema_requires_phenotypes(self):
        from activeraredx.schemas import AnalysisRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            AnalysisRequest(patient_id="test", observed_phenotypes=[])

    def test_config_defaults(self):
        from activeraredx.config import ActiveRareDxConfig

        config = ActiveRareDxConfig()
        assert config.model.gnn_out_channels == 512
        assert config.model.vae_latent_dim == 32
        assert config.model.conformal_alpha == 0.10
        assert config.training.batch_size == 256

    def test_deeprare_mock_import(self):
        from activeraredx.integrations.deeprare_mock import DeepRareMock
        mock = DeepRareMock()
        assert mock is not None

    def test_deeprare_mock_fallback(self):
        from activeraredx.integrations.deeprare_mock import DeepRareMock
        mock = DeepRareMock()
        result = asyncio.run(mock.diagnose(["HP:0001382"]))
        assert "differential" in result
        assert len(result["differential"]) > 0

    def test_action_mapper_no_obo(self):
        from activeraredx.modules.action_mapper import ActionMapper
        mapper = ActionMapper()
        action = mapper.map_phenotype_to_action("HP:0001382")
        assert "action_type" in action
        assert "cost_tier" in action

    def test_reanalysis_no_genemap(self):
        from activeraredx.modules.reanalysis import ReanalysisTrigger
        trigger = ReanalysisTrigger()
        result = trigger.check_reanalysis([], prior_test_date=None)
        assert "reanalysis_recommended" in result

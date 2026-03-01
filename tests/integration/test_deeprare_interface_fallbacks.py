"""DeepRare interface fallback-chain tests."""

import asyncio
from unittest.mock import AsyncMock

from activeraredx.integrations.deeprare_interface import DeepRareInterface


def test_live_success_takes_priority(sample_observed_phenotypes, sample_deeprare_differential):
    interface = DeepRareInterface()
    interface.use_live = True
    interface.live = AsyncMock()
    interface.gnn_mock = AsyncMock()
    interface.jaccard_mock = AsyncMock()

    interface.live.diagnose.return_value = {
        "differential": sample_deeprare_differential,
        "source": "deeprare_live",
    }

    result = asyncio.run(interface.diagnose(sample_observed_phenotypes, top_k=5))

    assert result["source"] == "deeprare_live"
    assert len(result["differential"]) == 2
    interface.gnn_mock.diagnose.assert_not_called()
    interface.jaccard_mock.diagnose.assert_not_called()


def test_live_error_falls_back_to_gnn(sample_observed_phenotypes, sample_deeprare_differential):
    interface = DeepRareInterface()
    interface.use_live = True
    interface.live = AsyncMock()
    interface.gnn_mock = AsyncMock()
    interface.jaccard_mock = AsyncMock()

    interface.live.diagnose.side_effect = RuntimeError("live unavailable")
    interface.gnn_mock.diagnose.return_value = {
        "differential": sample_deeprare_differential[:1],
        "source": "mock_gnn_cosine",
    }

    result = asyncio.run(interface.diagnose(sample_observed_phenotypes))

    assert result["source"] == "mock_gnn_cosine"
    assert result["differential"][0]["disease_id"] == "OMIM:100100"
    interface.jaccard_mock.diagnose.assert_not_called()


def test_empty_gnn_falls_back_to_jaccard(sample_observed_phenotypes):
    interface = DeepRareInterface()
    interface.use_live = False
    interface.live = None
    interface.gnn_mock = AsyncMock()
    interface.jaccard_mock = AsyncMock()

    interface.gnn_mock.diagnose.return_value = {"differential": [], "source": "mock_gnn_cosine"}
    interface.jaccard_mock.diagnose.return_value = {
        "differential": [{"disease_id": "OMIM:MOCK_1", "confidence": 1.0}],
        "source": "mock_jaccard",
    }

    result = asyncio.run(interface.diagnose(sample_observed_phenotypes))

    assert result["source"] == "mock_jaccard"
    assert result["differential"][0]["disease_id"] == "OMIM:MOCK_1"
    interface.jaccard_mock.diagnose.assert_called_once()


def test_force_mock_skips_live(sample_observed_phenotypes, sample_deeprare_differential):
    interface = DeepRareInterface()
    interface.use_live = True
    interface.live = AsyncMock()
    interface.gnn_mock = AsyncMock()
    interface.jaccard_mock = AsyncMock()

    interface.live.diagnose.return_value = {"differential": sample_deeprare_differential}
    interface.gnn_mock.diagnose.return_value = {
        "differential": sample_deeprare_differential[:1],
        "source": "mock_gnn_cosine",
    }

    result = asyncio.run(interface.diagnose(sample_observed_phenotypes, force_mock=True))

    assert result["source"] == "mock_gnn_cosine"
    interface.live.diagnose.assert_not_called()


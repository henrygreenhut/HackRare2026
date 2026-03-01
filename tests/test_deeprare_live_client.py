"""DeepRare live client network-contract tests with mocks."""

import asyncio

from activeraredx.integrations.deeprare_live import DeepRareLive


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, raise_exc=None):
        self._payload = payload or {}
        self.status_code = status_code
        self._raise_exc = raise_exc

    def raise_for_status(self):
        if self._raise_exc:
            raise self._raise_exc

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, post_response=None, get_response=None, timeout=30.0):
        self._post_response = post_response
        self._get_response = get_response
        self.timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False

    async def post(self, *_args, **_kwargs):
        return self._post_response

    async def get(self, *_args, **_kwargs):
        return self._get_response


def test_live_diagnose_standardizes_fields(monkeypatch):
    payload = {
        "differential": [
            {"omim_id": "OMIM:1", "name": "Disease A", "score": 0.8},
            {"disease_id": "OMIM:2", "disease_name": "Disease B", "confidence": 0.2},
        ]
    }
    fake_client = _FakeAsyncClient(post_response=_FakeResponse(payload=payload))
    monkeypatch.setattr(
        "activeraredx.integrations.deeprare_live.httpx.AsyncClient",
        lambda timeout: fake_client,
    )

    client = DeepRareLive(base_url="http://localhost:8080")
    result = asyncio.run(client.diagnose(["HP:0001382"], top_k=5))

    assert result["source"] == "deeprare_live"
    assert result["differential"][0]["disease_id"] == "OMIM:1"
    assert result["differential"][0]["disease_name"] == "Disease A"
    assert isinstance(result["differential"][0]["confidence"], float)


def test_live_diagnose_http_error_returns_error_payload(monkeypatch):
    import httpx

    fake_client = _FakeAsyncClient(
        post_response=_FakeResponse(raise_exc=httpx.HTTPStatusError(
            "fail", request=httpx.Request("POST", "http://x"), response=httpx.Response(500)
        ))
    )
    monkeypatch.setattr(
        "activeraredx.integrations.deeprare_live.httpx.AsyncClient",
        lambda timeout: fake_client,
    )

    client = DeepRareLive(base_url="http://localhost:8080")
    result = asyncio.run(client.diagnose(["HP:0001382"]))

    assert result["source"] == "deeprare_live"
    assert result["differential"] == []
    assert "error" in result


def test_health_check_true_when_200(monkeypatch):
    fake_client = _FakeAsyncClient(get_response=_FakeResponse(status_code=200))
    monkeypatch.setattr(
        "activeraredx.integrations.deeprare_live.httpx.AsyncClient",
        lambda timeout: fake_client,
    )

    client = DeepRareLive(base_url="http://localhost:8080")
    assert asyncio.run(client.health_check()) is True


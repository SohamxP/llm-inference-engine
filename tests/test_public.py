from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from engine import api


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    monkeypatch.setenv("PREFIX_CACHE_MIB", "64")
    monkeypatch.setattr(api.torch, "set_num_threads", lambda n: None)
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024),
                            parameters=lambda: [], device=api.torch.device("cpu"))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda *a, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *a: [0])
    with TestClient(api.app) as client:
        yield client


def test_public_capacity(demo, monkeypatch):
    assert demo.get("/engine").json()["public_demo"]
    assert demo.get("/cache").json()["budget_bytes"] == 0
    now = 100
    monkeypatch.setattr(api, "perf_counter", lambda: now)
    for i in range(24):
        if i == 12:
            now += 10
        response = demo.post("/generate", json={"prompt": "hello"},
                             params={"stream_text": bool(i % 2)})
        assert response.status_code == 200
    for path in ["/generate", "/generate?stream_text=true"]:
        response = demo.post(path, json={"prompt": "hello"},
                             headers={"X-Forwarded-For": "192.0.2.1", "X-Real-IP": "192.0.2.2"})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "50"
    assert demo.post("/generate/", json={"prompt": "x"}).status_code in (405, 429)
    assert demo.post("/benchmark", json={}).status_code in (404, 405)
    assert demo.get("/health").json() == {"active": 0, "queued": 0}
    now += 50
    assert demo.post("/generate", json={"prompt": "hello"}).status_code == 200


@pytest.mark.parametrize("body", [
    '{"prompt":"sensitive","temperature":NaN}', '{"prompt":"x","temperature":1e1000}',
    '{"prompt":"\\ud800"}', '{"prompt":', '{"prompt":"x","max_new_tokens":true}',
    '{"prompt":"x","temperature":false}', '{"prompt":"x","temperature":-1}',
    '{"prompt":"x","temperature":2.1}', '{"prompt":"x","max_new_tokens":129}',
    '{"prompt":"x","max_new_tokens":0}', '{"prompt":"x","seed":-1}',
])
def test_bad_body(demo, body):
    response = demo.post("/generate", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "sensitive" not in response.text
    assert not api.app.state.scheduler.admissions


def test_public_limits(demo):
    for n in (4097, 897):
        assert demo.post("/generate", json={"prompt": "x"*n, "max_new_tokens": 128}).status_code == 422
    assert demo.post("/generate", json={"prompt": "x"*896, "max_new_tokens": 128,
                                        "temperature": 2, "seed": 0}).status_code == 200
    assert demo.post("/generate", content=b"x" * 65537).status_code == 413

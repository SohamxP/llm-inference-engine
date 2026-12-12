import asyncio
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from engine import api


def test_queue():
    async def check():
        from types import SimpleNamespace

        model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))
        scheduler = api.Scheduler(model, SimpleNamespace(encode=list))
        for _ in range(16):
            scheduler.submit(api.Generation(prompt="hi"))
        with pytest.raises(HTTPException) as error:
            scheduler.submit(api.Generation(prompt="hi"))
        assert error.value.status_code == 503
    asyncio.run(check())


def test_stream(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda ids, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api, "batch", lambda *args: iter([(0, 1, None), (0, 2, "length")]))
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"queued": 0}
        for prompt in ("", "x"*897):
            assert client.post("/generate", json={"prompt": prompt}).status_code == 422
        response = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 2})
        events = [json.loads(line) for line in response.iter_lines()]
        assert [event["token_id"] for event in events] == [1, 2]
        assert events[-1]["text"] == "ok"


def test_worker_recovers_after_failure(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda ids, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))

    def fail(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr(api, "batch", fail)
    with TestClient(api.app) as client:
        assert client.post("/generate", json={"prompt": "x"}).json() == {"error": "Generation failed"}
        monkeypatch.setattr(api, "batch", lambda *args: [(0, 0, "eos")])
        assert client.post("/generate", json={"prompt": "x"}).json()["finish_reason"] == "eos"

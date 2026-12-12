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
    tokens = iter([1, 2])
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [next(tokens)])
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"queued": 0, "active": 0}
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

    monkeypatch.setattr(api.ContinuousBatch, "advance", fail)
    with TestClient(api.app) as client:
        assert client.post("/generate", json={"prompt": "x"}).json() == {"error": "Generation failed"}
        monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [0])
        assert client.post("/generate", json={"prompt": "x"}).json()["finish_reason"] == "eos"


def test_refill_and_cancel(monkeypatch):
    from types import SimpleNamespace

    async def check():
        model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))
        tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda *a, **kw: "")
        scheduler = api.Scheduler(model, tokenizer)
        calls = []

        def advance(self, keep, prompts, temperatures):
            calls.append((keep, prompts))
            if len(calls) == 2:
                long.cancelled.set()
            return [1] * len(temperatures)

        monkeypatch.setattr(api.ContinuousBatch, "advance", advance)
        long = scheduler.submit(api.Generation(prompt="a", max_new_tokens=10))
        for c in "bcd":
            scheduler.submit(api.Generation(prompt=c, max_new_tokens=1))
        last = scheduler.submit(api.Generation(prompt="e", max_new_tokens=2))
        worker = asyncio.create_task(scheduler.run())
        try:
            await asyncio.wait_for(last.events.get(), 2)
            assert (await asyncio.wait_for(last.events.get(), 2))["finish_reason"] == "length"
            assert calls[1:] == [([0], [["e"]]), ([1], [])]
            assert long.events.qsize() == 1
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
    asyncio.run(check())


def test_disable_prefix_storage(monkeypatch):
    monkeypatch.setenv("PREFIX_CACHE_MIB", "0")
    cache = api.Scheduler(None, None).prefixes
    prompt = [1] * 200
    assert cache.prepare([prompt]) == (200, None)
    cache.remember([prompt], None)
    assert not cache.entries and cache.bytes == 0

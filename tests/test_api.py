import asyncio
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from engine import api


def test_queue():
    async def check():
        from types import SimpleNamespace

        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
        scheduler = api.Scheduler(model, SimpleNamespace(encode=list))
        for _ in range(16):
            scheduler.submit(api.Generation(prompt="hi"))
        with pytest.raises(HTTPException) as error:
            scheduler.submit(api.Generation(prompt="hi"))
        assert error.value.status_code == 503
    asyncio.run(check())


def test_stream(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda ids, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    tokens = iter([1, 2])
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [next(tokens)])
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"queued": 0, "active": 0}
        for prompt in ("", "x"*993):
            assert client.post("/generate", json={"prompt": prompt}).status_code == 422
        response = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 2})
        events = [json.loads(line) for line in response.iter_lines()]
        assert [event["token_id"] for event in events] == [1, 2]
        assert events[-1]["text"] == "ok"


def test_worker_recovers_after_failure(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda ids, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))

    def fail(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr(api.ContinuousBatch, "advance", fail)
    with TestClient(api.app) as client:
        assert client.post("/generate", json={"prompt": "x"}).json() == {"error": "Generation failed"}
        monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [0])
        assert client.post("/generate", json={"prompt": "x"}).json()["finish_reason"] == "eos"
        metrics = client.get("/metrics").text
        assert 'llm_requests_total{outcome="error"} 1.0' in metrics
        assert 'llm_requests_total{outcome="eos"} 1.0' in metrics
        assert "llm_completion_seconds_count 1.0" in metrics


@pytest.mark.parametrize("backend", ["dense", "paged"])
def test_refill_and_cancel(monkeypatch, backend):
    monkeypatch.setenv("KV_BACKEND", backend)
    from types import SimpleNamespace

    async def check():
        from transformers import GPT2Config, GPT2LMHeadModel

        model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=8,
                                          n_positions=32, vocab_size=32)).eval()
        tokenizer = SimpleNamespace(encode=lambda text: [ord(text) - ord("a") + 1],
                                    eos_token_id=None, decode=lambda *a, **kw: "")
        original = api.ContinuousBatch.advance
        scheduler = api.Scheduler(model, tokenizer)
        calls = []

        def advance(self, keep, prompts, temperatures, generators):
            calls.append((keep, prompts))
            if len(calls) == 2:
                long.cancelled.set()
            return original(self, keep, prompts, temperatures, generators)

        monkeypatch.setattr(api.ContinuousBatch, "advance", advance)
        long = scheduler.submit(api.Generation(prompt="a", max_new_tokens=10))
        for c in "bcd":
            scheduler.submit(api.Generation(prompt=c, max_new_tokens=1))
        last = scheduler.submit(api.Generation(prompt="e", max_new_tokens=2))
        worker = asyncio.create_task(scheduler.run())
        try:
            await asyncio.wait_for(last.events.get(), 2)
            assert (await asyncio.wait_for(last.events.get(), 2))["finish_reason"] == "length"
            assert calls[1:] == [([0], [[5]]), ([1], [])]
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


def test_metrics_lifetime_and_privacy(monkeypatch):
    from types import SimpleNamespace

    from prometheus_client.parser import text_string_to_metric_families

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda *a, **kw: "private output")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [1])

    def scrape(client):
        response = client.get("/metrics")
        assert response.headers["content-type"].startswith("text/plain")
        assert "private" not in response.text
        return {(s.name, tuple(s.labels.items())): s.value
                for family in text_string_to_metric_families(response.text)
                for s in family.samples}

    with TestClient(api.app) as client:
        client.post("/generate", json={"prompt": "private input", "max_new_tokens": 3}).raise_for_status()
        samples = scrape(client)
        assert samples["llm_generated_tokens_total", ()] == 3
        assert samples["llm_requests_total", (("outcome", "length"),)] == 1
        assert samples["llm_requests_total", (("outcome", "cancelled"),)] == 0
        for phase in ("queue", "first_token", "completion"):
            assert samples[f"llm_{phase}_seconds_count", ()] == 1
        assert (0 < samples["llm_queue_seconds_sum", ()]
                <= samples["llm_first_token_seconds_sum", ()]
                <= samples["llm_completion_seconds_sum", ()])
    with TestClient(api.app) as client:
        assert scrape(client)["llm_generated_tokens_total", ()] == 0


@pytest.mark.parametrize("limit", [1, 32, 128])
def test_request_context_boundary(limit):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    scheduler = api.Scheduler(model, SimpleNamespace(encode=list))
    prompt = "a" * (1024 - limit)
    scheduler.submit(api.Generation(prompt=prompt, max_new_tokens=limit))
    with pytest.raises(HTTPException) as error:
        scheduler.submit(api.Generation(prompt=prompt + "a", max_new_tokens=limit))
    assert error.value.status_code == 422
    assert len(scheduler.waiting) == 1


def test_body_limit_before_tokenization(monkeypatch):
    from types import SimpleNamespace

    encoded = []
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=lambda p: encoded.append(p) or [1],
                                eos_token_id=0, decode=lambda *a, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [0])
    prompt = "🌍" * 4096
    body = json.dumps({"prompt": prompt}).encode().ljust(api.MAX_BODY_BYTES)
    headers = {"Content-Type": "application/json"}
    with TestClient(api.app) as client:
        assert client.post("/generate", content=body + b" ", headers=headers).status_code == 413
        assert not encoded
        assert client.post("/generate", content=body, headers=headers).status_code == 200
        assert encoded == [prompt]


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.2, "42"])
def test_invalid_seed(seed):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        api.Generation(prompt="test", temperature=.8, seed=seed)


def test_stream_text_opt_in(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    def decode(ids, **kwargs):
        return ["a", "a\ufffd", "a🌍"][len(ids)-1]

    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=decode)
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [1])
    with TestClient(api.app) as client:
        body = {"prompt": "hi", "max_new_tokens": 3}
        plain = client.post("/generate", json=body)
        assert "text" not in json.loads(next(plain.iter_lines()))
        stream = client.post("/generate?stream_text=true", json=body)
        assert [json.loads(line)["text"] for line in stream.iter_lines()] == ["a", "a", "a🌍"]


@pytest.mark.skipif(not (api.frontend / "index.html").exists(), reason="requires built Vue app")
def test_playground_assets(monkeypatch):
    import re

    monkeypatch.setattr(api, "load_model", lambda: (None, None))
    with TestClient(api.app) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Inference Lab" in page.text
        scripts = re.findall(r'src="(/assets/[^"]+\.js)"', page.text)
        assert scripts and all(client.get(path).status_code == 200 for path in scripts)
        assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("backend", ["dense", "paged"])
def test_cancel_during_partial_prefill(monkeypatch, backend):
    from types import SimpleNamespace
    from transformers import GPT2Config, GPT2LMHeadModel
    from engine.decode import steps
    import torch

    monkeypatch.setenv("SCHED_TOKEN_BUDGET", "2")
    monkeypatch.setenv("KV_BACKEND", backend)
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=8,
                                      n_positions=32, vocab_size=32)).eval()
    tokenizer = SimpleNamespace(encode=lambda s: [int(c) for c in s], eos_token_id=None,
                                decode=lambda *a, **kw: "")

    async def check():
        scheduler = api.Scheduler(model, tokenizer)
        def submit(prompt):
            return scheduler.submit(api.Generation(prompt=prompt, max_new_tokens=3))
        short, long, waiting = [submit(p) for p in ("1", "2345678", "321")]
        turns = []

        def trace(jobs, work, tokens):
            turns.append(work)
            assert sum(count for _, _, count in work) <= 2
            if len(turns) == 2:
                scheduler.cancel(long)
        scheduler.trace = trace
        worker = asyncio.create_task(scheduler.run())
        try:
            for job in (short, waiting):
                events = [await asyncio.wait_for(job.events.get(), 5) for _ in range(3)]
                expected = [t.item() for t, _ in steps(model, torch.tensor([job.ids]), 3)]
                assert [e["token_id"] for e in events] == expected
            assert not long.generated and long.events.empty()
            assert turns[1] == [(0, "decode", 1), (1, "prefill", 1)]
            assert scheduler.active == 0
            if scheduler.storage:
                assert scheduler.storage.pool.stats()["used_blocks"] == 0
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
    asyncio.run(check())


@pytest.mark.parametrize("backend", ["dense", "paged"])
def test_kv_admission_and_bounded_bypass(monkeypatch, backend):
    from types import SimpleNamespace
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(GPT2Config(n_positions=64, n_layer=1, n_head=1, n_embd=8))
    monkeypatch.setenv("KV_BACKEND", backend)
    monkeypatch.setenv("SCHED_KV_TOKENS", "64")
    monkeypatch.setenv("SCHED_TOKEN_BUDGET", "8")
    scheduler = api.Scheduler(model, SimpleNamespace(encode=list))
    def submit(n):
        return scheduler.submit(api.Generation(prompt="a" * n, max_new_tokens=1))
    active, large = submit(31), submit(48)
    small = [submit(1) for _ in range(4)]
    jobs = []
    scheduler.admit(jobs)
    assert jobs == [active, *small[:2]]
    scheduler.admit([active])
    assert list(scheduler.waiting) == [large, *small[2:]]
    jobs = []
    scheduler.admit(jobs)
    assert jobs[0] is large and scheduler.reserved_slots(jobs) <= 64
    if backend == "paged":
        assert scheduler.storage.pool.stats()["free_blocks"] == 4


def test_dense_padded_limit(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("SCHED_KV_TOKENS", "12")
    scheduler = api.Scheduler(SimpleNamespace(config=SimpleNamespace(max_position_embeddings=64)),
                              SimpleNamespace(encode=list))
    with pytest.raises(HTTPException) as error:
        scheduler.submit(api.Generation(prompt="x" * 13, max_new_tokens=1))
    assert error.value.status_code == 422
    for n in (8, 3):
        scheduler.submit(api.Generation(prompt="x" * n, max_new_tokens=1))
    jobs = []
    scheduler.admit(jobs)
    assert len(jobs) == 1 and len(scheduler.waiting) == 1


@pytest.mark.parametrize(("policy", "first_size", "after_departure"), [
    ("serial", 1, 1), ("fixed", 4, 3), ("continuous", 4, 4),
])
def test_admission_policy_refill(monkeypatch, policy, first_size, after_departure):
    from types import SimpleNamespace

    monkeypatch.setenv("SCHED_POLICY", policy)
    scheduler = api.Scheduler(SimpleNamespace(config=SimpleNamespace(max_position_embeddings=64)),
                              SimpleNamespace(encode=list))
    for i in range(6):
        scheduler.submit(api.Generation(prompt=str(i), max_new_tokens=2))
    jobs = []
    scheduler.admit(jobs)
    assert len(jobs) == first_size
    jobs.pop(0)
    scheduler.admit(jobs)
    assert len(jobs) == after_departure

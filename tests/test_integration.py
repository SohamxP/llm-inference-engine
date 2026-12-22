import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from engine.api import app
from engine.decode import steps


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
@pytest.mark.parametrize("backend", ["dense", "paged"])
def test_concurrent_generation(monkeypatch, backend):
    monkeypatch.setenv("KV_BACKEND", backend)
    import torch

    with TestClient(app) as client:
        scheduler = app.state.scheduler

        def request(i):
            prompt = "The future of artificial intelligence is" * i
            response = client.post("/generate", json={"prompt": prompt, "max_new_tokens": i+3})
            response.raise_for_status()
            return prompt, [json.loads(line) for line in response.iter_lines()]

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(request, range(1, 5)))
        for i, (prompt, events) in enumerate(results, 1):
            ids = torch.tensor([scheduler.tokenizer.encode(prompt)], device=scheduler.model.device)
            expected = []
            for token, _ in steps(scheduler.model, ids, i+3, cached=False):
                expected.append(token.item())
                if token.item() == scheduler.tokenizer.eos_token_id:
                    break
            assert [event["token_id"] for event in events] == expected
            assert events[-1]["text"] == scheduler.tokenizer.decode(expected, skip_special_tokens=True)


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
@pytest.mark.parametrize("backend", ["dense", "paged"])
@pytest.mark.parametrize("budget", [0, 17])
def test_shared_prefix_across_requests(monkeypatch, backend, budget):
    monkeypatch.setenv("SCHED_TOKEN_BUDGET", str(budget))
    monkeypatch.setenv("KV_BACKEND", backend)
    monkeypatch.setenv("PREFIX_CACHE_MIB", "64")
    import torch

    with TestClient(app) as client:
        scheduler = app.state.scheduler
        for suffix in (" today", " tomorrow"):
            prompt = "The future of artificial intelligence is" * 24 + suffix
            response = client.post("/generate", json={"prompt": prompt, "max_new_tokens": 5})
            response.raise_for_status()
            events = [json.loads(line) for line in response.iter_lines()]
            ids = torch.tensor([scheduler.tokenizer.encode(prompt)], device=scheduler.model.device)
            expected = []
            for token, _ in steps(scheduler.model, ids, 5, cached=False):
                expected.append(token.item())
                if token.item() == scheduler.tokenizer.eos_token_id:
                    break
            assert [event["token_id"] for event in events] == expected
        stats = client.get("/cache").json()
        assert stats["requests"] == 2 and stats["hits"] == 1
        assert stats["reused_tokens"] == 128
        assert 0 < stats["bytes"] <= stats["budget_bytes"]
        metrics = client.get("/metrics").text
        assert "llm_prefix_requests_total 2.0" in metrics
        assert "llm_prefix_hits_total 1.0" in metrics
        assert "llm_prefix_reused_tokens_total 128.0" in metrics


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
def test_full_context_mixed_batch():
    import torch

    from engine.continuous import ContinuousBatch

    with TestClient(app) as client:
        scheduler = app.state.scheduler
        model = scheduler.model
        prompts = [scheduler.tokenizer.encode(" a" * n) for n in (1023, 896)]
        assert list(map(len, prompts)) == [1023, 896]
        group = ContinuousBatch(model, scheduler.prefixes)
        first = group.advance([], prompts, [0., 0.])
        short = torch.tensor([prompts[0]], device=model.device)
        assert first[0] == next(steps(model, short, 1))[0].item()
        actual = [first[1], group.advance([1], [], [0.])[0]]
        assert group.lengths == [897]
        assert group.cache.layers[0].keys.size(2) == 897
        for _ in range(126):
            actual.extend(group.advance([0], [], [0.]))
        ids = torch.tensor([prompts[1]], device=model.device)
        assert actual == [token.item() for token, _ in steps(model, ids, 128)]


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
def test_seeded_replay():
    with TestClient(app) as client:
        def sample(seed, temperature=.8, prompt="The future of artificial intelligence is"):
            response = client.post("/generate", json={
                "prompt": prompt, "max_new_tokens": 16, "temperature": temperature, "seed": seed,
            })
            response.raise_for_status()
            events = [json.loads(line) for line in response.iter_lines()]
            assert events[-1]["finish_reason"] in ("eos", "length")
            return [event["token_id"] for event in events]

        reference = sample(0)
        with ThreadPoolExecutor(4) as pool:
            requests = [pool.submit(sample, None, .7, "Hello"),
                        pool.submit(sample, 0), pool.submit(sample, 2**32-1),
                        pool.submit(sample, 0)]
            other, a, b, c = [request.result() for request in requests]
        assert other and reference == a == c
        assert b != reference
        assert sample(42, 0) == sample(None, 0)


@pytest.mark.skipif(not os.getenv("RUN_SMOLLM_TESTS"), reason="requires pinned SmolLM2 weights")
@pytest.mark.parametrize("backend", ["dense", "paged"])
@pytest.mark.parametrize("budget", [0, 17])
def test_smollm_serving(monkeypatch, backend, budget):
    import asyncio
    import torch
    from engine.api import Generation

    monkeypatch.setenv("ENGINE_MODEL", "smollm2-135m")
    monkeypatch.setenv("KV_BACKEND", backend)
    monkeypatch.setenv("SCHED_TOKEN_BUDGET", str(budget))
    monkeypatch.delenv("SCHED_KV_TOKENS", raising=False)
    prefix = " a" * 68
    with TestClient(app) as client:
        scheduler = app.state.scheduler
        info = client.get("/engine").json()
        assert (info["model"], info["context"], info["parameters"]) == ("SmolLM2-135M", 8192, 134515008)
        assert scheduler.kv_limit == 2048
        if scheduler.storage:
            assert scheduler.storage.pool.stats()["reserved_bytes"] == 90 * 1024**2

        def reference(prompt, limit):
            ids = scheduler.tokenizer(prompt, return_tensors="pt").input_ids.to(scheduler.model.device)
            result = scheduler.model.weights.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=limit,
                use_cache=False, pad_token_id=scheduler.tokenizer.eos_token_id)
            return result[0, ids.size(1):].tolist()

        response = client.post("/generate", json={"prompt": prefix, "max_new_tokens": 2})
        response.raise_for_status()
        assert [json.loads(line)["token_id"] for line in response.iter_lines()] == reference(prefix, 2)
        # Queue a complete burst before the worker selects its first four rows.
        requests = [(prefix + " red", 8), ("Hello", 1), ("Green", 4), ("Blue", 2), (prefix + " sky", 3)]
        turns = []

        async def burst():
            jobs = [scheduler.submit(Generation(prompt=p, max_new_tokens=n)) for p, n in requests]
            scheduler.trace = lambda active, *_: turns.append([jobs.index(job) for job in active])
            for job in jobs:
                while True:
                    event = await asyncio.wait_for(job.events.get(), 10)
                    assert "error" not in event
                    if event["finish_reason"]:
                        break
            return [job.generated for job in jobs]

        outputs = client.portal.call(burst)
        assert turns[0] == [0, 1, 2, 3]
        assert any(0 in rows and 4 in rows and 1 not in rows for rows in turns)
        assert outputs == [reference(p, n) for p, n in requests]
        assert client.get("/cache").json()["reused_tokens"] >= 64
